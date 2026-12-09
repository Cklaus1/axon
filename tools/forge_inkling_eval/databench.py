#!/usr/bin/env python3
"""Track F — DataBench: Empirical Data-Quality, Dedup, RLVR-Mix & Curriculum Ablation Harness.

Trains the exact same small causal Transformer (RMSNorm + RoPE + SwiGLU) for the
exact same iso-token budget and random seed across 8 composable data regimes, and
evaluates every regime on the EXACT SAME fixed held-out validation set:

  1. ``uniform_raw``            — raw pool with natural boilerplate/near-duplicates
  2. ``exact_ngram_dedup``      — SHA-256 exact + 64-char shingle Jaccard near-dedup
  3. ``difficulty_curriculum``  — easy-to-hard ordering by complexity score
  4. ``rlvr_verified_upweight`` — 2.5x sampling weight on verified RLVR + OmniWorld docs
  5. ``dedup_rlvr_curriculum``  — dedup + RLVR upweight + easy-to-hard curriculum
  6. ``dedup_code70_omni30``    — dedup + normalized 0.70 code / 0.30 omniworld mix
  7. ``dedup_code50_omni50``    — dedup + normalized 0.50 code / 0.50 omniworld mix
  8. ``dedup_hard_rlvr_mix``    — dedup + soft progressive hard-RLVR curriculum

Host & Benchmark Safety Invariants:
  * GPU 0 ONLY — refuses cuda:1, cere-t4, gpu1, :18307, :18308.
  * Strict Holdout-B Sealing — refuses any holdout_b / blind_holdout content (0 leaks).
  * Frozen Baselines Untouched — refuses writing to any frozen baseline JSON.

Usage:
  databench.py --self-test
  databench.py --profile gpu-15m --device cuda:0 --steps 250 --write
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import torch
import torch.nn as nn
import torch.nn.functional as F

ET = ZoneInfo("America/New_York")

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_CODE_ROOT = Path("/home/cklaus/projects/axon/tools")
DEFAULT_OMNIWORLD_PATH = Path("/var/lib/axon-forge/distill/omniworld_phase3_24k/omniworld_qwen4_graft_records.jsonl")
DEFAULT_RLVR_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
# Fallback checked when the default (phase-3 graft records) file is missing.
OMNIWORLD_FALLBACK_PATH = Path("/var/lib/axon-forge/distill/omniworld_phase2/omniworld_trajectories.jsonl")

_FORBIDDEN_DEVICES = ("cuda:1", "cere-t4", "gpu1", ":18307", ":18308")
_FROZEN_BASELINES = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})
_HOLDOUT_RE = re.compile(r"holdout[_-]?b|blind[_-]?holdout", re.IGNORECASE)

PROFILES: dict[str, dict[str, int]] = {
    "smoke":   {"n_layer": 2, "n_head": 4, "d_model": 128, "seq_len": 128, "batch_size": 8,  "steps": 12},
    "fast":    {"n_layer": 4, "n_head": 4, "d_model": 256, "seq_len": 256, "batch_size": 16, "steps": 120},
    "gpu-15m": {"n_layer": 6, "n_head": 8, "d_model": 512, "seq_len": 512, "batch_size": 16, "steps": 250},
}

REGIMES: tuple[str, ...] = (
    "uniform_raw",
    "exact_ngram_dedup",
    "difficulty_curriculum",
    "rlvr_verified_upweight",
    "dedup_rlvr_curriculum",
    "dedup_code70_omni30",
    "dedup_code50_omni50",
    "dedup_hard_rlvr_mix",
)

# Normalized code/omniworld mixture regimes: (omniworld target mass, code-group target mass).
_CODE_OMNI_MASS: dict[str, tuple[float, float]] = {
    "dedup_code70_omni30": (0.30, 0.70),
    "dedup_code50_omni50": (0.50, 0.50),
}
# Soft hard-RLVR curriculum regime + its complexity phase transition point.
_HARD_RLVR_MIX = "dedup_hard_rlvr_mix"
_HARD_CURR_FRAC = 0.35


# ---------------------------------------------------------------------------
# Hard Safety Guards
# ---------------------------------------------------------------------------
def assert_gpu0_only(device: str) -> None:
    low = str(device).strip().lower()
    for bad in _FORBIDDEN_DEVICES:
        if bad in low:
            raise ValueError(f"Refusing forbidden GPU-1 / prod target: {device!r}")
    if low.startswith("cuda:") and low != "cuda:0":
        raise ValueError(f"Only cuda:0 or cpu permitted, got {device!r}")


def assert_not_holdout(text_or_id: str) -> None:
    if _HOLDOUT_RE.search(str(text_or_id)):
        raise ValueError(f"Refusing Holdout-B reference (strictly sealed): {str(text_or_id)[:80]!r}")


def assert_safe_output(path: Path) -> None:
    name = path.name
    if name in _FROZEN_BASELINES:
        raise ValueError(f"Refusing to overwrite frozen baseline: {path}")
    for bad in _FORBIDDEN_DEVICES:
        if bad in str(path).lower():
            raise ValueError(f"Refusing forbidden output path: {path}")


# ---------------------------------------------------------------------------
# Document Representation, Complexity Scoring, and Dedup
# ---------------------------------------------------------------------------
@dataclass
class DataDoc:
    doc_id: str
    source: str          # "code" | "rlvr_verified" | "omniworld" | "boilerplate"
    verified: bool
    text: str
    sha256: str
    complexity: float    # Shannon byte entropy + structural token density
    tokens: list[int]


def _shannon_complexity(text: str) -> float:
    raw = text.encode("utf-8", errors="ignore")
    if not raw:
        return 0.0
    counts: dict[int, int] = {}
    for b in raw:
        counts[b] = counts.get(b, 0) + 1
    n = float(len(raw))
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    # Structural density: brackets, operators, keywords per byte
    struct_chars = sum(1 for ch in text if ch in "{}[]():;=<>&|+-*/")
    struct_ratio = struct_chars / max(len(text), 1)
    return round(entropy + 4.0 * struct_ratio, 4)


def _shingles(text: str, width: int = 64, stride: int = 32, max_shingles: int = 32) -> set[int]:
    if len(text) <= width:
        return {int(hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12], 16)}
    out: set[int] = set()
    for i in range(0, len(text) - width + 1, stride):
        chunk = text[i:i + width]
        out.add(int(hashlib.sha256(chunk.encode("utf-8", errors="ignore")).hexdigest()[:12], 16))
        if len(out) >= max_shingles:
            break
    return out


def dedup_docs(docs: list[DataDoc], jaccard_threshold: float = 0.8) -> list[DataDoc]:
    """SHA-256 exact dedup + 64-char shingle Jaccard near-dedup."""
    seen_sha: set[str] = set()
    kept: list[DataDoc] = []
    kept_shingles: list[set[int]] = []
    for d in docs:
        if d.sha256 in seen_sha:
            continue
        sh = _shingles(d.text)
        is_near_dup = False
        for prev in kept_shingles:
            inter = len(sh & prev)
            if inter == 0:
                continue
            union = len(sh | prev)
            if union > 0 and (inter / union) >= jaccard_threshold:
                is_near_dup = True
                break
        if not is_near_dup:
            seen_sha.add(d.sha256)
            kept.append(d)
            kept_shingles.append(sh)
    return kept


class _TokenizerAdapter:
    def __init__(self, tokenizer_path: Path | None = None) -> None:
        self.bpe = None
        self.vocab_size = 256
        self.mode = "byte"
        if tokenizer_path is not None and tokenizer_path.is_file():
            from tokenizers import Tokenizer  # type: ignore
            self.bpe = Tokenizer.from_file(str(tokenizer_path))
            self.vocab_size = int(self.bpe.get_vocab_size())
            self.mode = "bpe"

    def encode(self, text: str) -> list[int]:
        if self.bpe is not None:
            return list(self.bpe.encode(text).ids)
        return list(text.encode("utf-8", errors="ignore"))

    def bytes_per_token(self, texts: list[str], tok_count: int) -> float:
        n_bytes = sum(len(t.encode("utf-8", errors="ignore")) for t in texts)
        return max(n_bytes / max(tok_count, 1), 1e-6)


def _make_doc(doc_id: str, source: str, verified: bool, text: str, tok: _TokenizerAdapter) -> DataDoc | None:
    if len(text.strip()) < 64:
        return None
    if _HOLDOUT_RE.search(doc_id) or _HOLDOUT_RE.search(text[:512]):
        return None
    sha = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    tokens = tok.encode(text)
    if len(tokens) < 32:
        return None
    return DataDoc(
        doc_id=doc_id,
        source=source,
        verified=verified,
        text=text,
        sha256=sha,
        complexity=_shannon_complexity(text),
        tokens=tokens,
    )


def build_synthetic_hermetic_docs(tok: _TokenizerAdapter, n_docs: int = 80) -> list[DataDoc]:
    """Deterministic hermetic multi-source corpus for `--self-test`."""
    docs: list[DataDoc] = []
    for i in range(n_docs):
        if i % 3 == 0:
            src, ver = "code", False
            txt = (
                f"def solve_window_{i}(xs: list[int], k: int) -> int:\n"
                f"    acc = {i % 7}\n"
                f"    for idx, v in enumerate(xs):\n"
                f"        if (idx + v) % max(k, 1) == {i % 5}:\n"
                f"            acc += (v * {i + 3}) ^ (idx << 1)\n"
                f"    return acc & 0xFFFF\n"
            ) * 3
        elif i % 3 == 1:
            src, ver = "rlvr_verified", True
            txt = (
                f"# verified_pass=1 wrong_acc=0 task=rlvr_{i}\n"
                f"fn checked_add_wrap_{i}(a: u64, b: u64) -> Option<u64> {{\n"
                f"    let s = a.checked_add(b)?;\n"
                f"    if s > {1000 + i * 17} {{ Some(s - {i + 1}) }} else {{ Some(s) }}\n"
                f"}}\n"
                f"assert_eq!(checked_add_wrap_{i}(10, 20), Some(30));\n"
            ) * 3
        else:
            src, ver = "omniworld", True
            txt = json.dumps({
                "episode_id": f"ep_{i}",
                "world_mode": ["coding", "ui_ux", "game"][i % 3],
                "tick": i,
                "action": ["step", "click", "jump"][i % 3],
                "invariants": {"wrong_acc": 0, "score": i * 3, "hp": 100 - (i % 20)},
                "sense": {"sfx": ["chime_pass"], "mood": "calm_synth", "intensity": round(0.2 + 0.01 * (i % 50), 3)},
            }) + "\n" + (f"state_delta_{i}: pos=[{i % 9}, {(i * 2) % 7}, 0] vel=[1, 0, 0] ok=true\n" * 4)
        d = _make_doc(f"synth_{src}_{i}", src, ver, txt, tok)
        if d is not None:
            docs.append(d)
    return docs


def _resolve_omniworld_path(path: Path) -> Path:
    """Prefer the phase-3 graft records when present; else the phase-2 trajectory file."""
    if path.is_file():
        return path
    if OMNIWORLD_FALLBACK_PATH.is_file():
        return OMNIWORLD_FALLBACK_PATH
    return path


def load_real_corpus_docs(
    tok: _TokenizerAdapter,
    *,
    code_root: Path = DEFAULT_CODE_ROOT,
    omniworld_path: Path = DEFAULT_OMNIWORLD_PATH,
    rlvr_sft_path: Path = DEFAULT_RLVR_SFT_PATH,
    max_code_files: int = 90,
    max_omni_chunks: int = 60,
    max_rlvr_records: int = 80,
) -> list[DataDoc]:
    """Load real code + OmniWorld trajectories + RLVR SFT records with strict Holdout-B filtering."""
    docs: list[DataDoc] = []
    omniworld_path = _resolve_omniworld_path(omniworld_path)

    # 1. Real code files (chunked to ~2.5 KB docs)
    if code_root.is_dir():
        files = sorted(
            p for p in code_root.rglob("*")
            if p.is_file() and p.suffix in (".py", ".rs", ".c", ".cu", ".h")
            and "__pycache__" not in p.parts and "target" not in p.parts
        )[:max_code_files]
        for p in files:
            try:
                raw = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for c_idx in range(0, min(len(raw), 7500), 2500):
                chunk = raw[c_idx:c_idx + 2500]
                d = _make_doc(f"code:{p.name}:{c_idx}", "code", False, chunk, tok)
                if d is not None:
                    docs.append(d)

    # 2. Real harvested OmniWorld 3-world transitions (bundled 8 transitions/doc)
    if omniworld_path.is_file():
        buf: list[str] = []
        chunk_idx = 0
        with open(omniworld_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                buf.append(line.strip())
                if len(buf) >= 8:
                    d = _make_doc(f"omniworld:{chunk_idx}", "omniworld", True, "\n".join(buf), tok)
                    if d is not None:
                        docs.append(d)
                    buf = []
                    chunk_idx += 1
                    if chunk_idx >= max_omni_chunks:
                        break

    # 3. Real RLVR/micode verified coding SFT trajectories
    if rlvr_sft_path.is_file():
        with open(rlvr_sft_path, "r", encoding="utf-8", errors="ignore") as fh:
            for r_idx, line in enumerate(fh):
                if r_idx >= max_rlvr_records or not line.strip():
                    break
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = json.dumps({
                    "domain": rec.get("domain", "coding"),
                    "prompt": str(rec.get("prompt", ""))[:800],
                    "diff": str(rec.get("diff", rec.get("chosen_diff", "")))[:1800],
                })
                d = _make_doc(f"rlvr:{r_idx}", "rlvr_verified", True, txt, tok)
                if d is not None:
                    docs.append(d)

    if len(docs) < 20:
        docs.extend(build_synthetic_hermetic_docs(tok, n_docs=60))
    return docs


def split_train_val_and_inject_raw_boilerplate(
    docs: list[DataDoc],
    tok: _TokenizerAdapter,
    *,
    boilerplate_frac: float = 0.15,
) -> tuple[list[DataDoc], list[DataDoc]]:
    """Deterministic SHA-256 split (mod 10 == 0 -> fixed sealed val).

    Injects a controlled near-duplicate boilerplate slice ONLY into the raw
    training pool (never val) so deduplication impact is honestly measurable.
    """
    train_docs: list[DataDoc] = []
    val_docs: list[DataDoc] = []
    for d in docs:
        bucket = int(d.sha256[:8], 16) % 10
        if bucket == 0:
            val_docs.append(d)
        else:
            train_docs.append(d)
    if not val_docs and len(train_docs) > 4:
        val_docs = train_docs[-max(2, len(train_docs) // 10):]
        train_docs = train_docs[:-len(val_docs)]

    # Controlled 15% boilerplate/near-duplicate slice in raw training pool only
    n_dup = max(2, int(len(train_docs) * boilerplate_frac))
    bp_base = (
        "# AUTO-GENERATED BOILERPLATE HEADER LICENSE MIT\n"
        "def noop_stub_wrapper(arg_a=None, arg_b=None, arg_c=None):\n"
        "    return {'status': 'ok', 'code': 200, 'noop': True}\n"
    ) * 5
    for k in range(n_dup):
        txt = bp_base + f"# copy_tag={k % 3}\n"
        d = _make_doc(f"boilerplate:{k}", "boilerplate", False, txt, tok)
        if d is not None:
            train_docs.append(d)
    return train_docs, val_docs


# ---------------------------------------------------------------------------
# Compact Causal Transformer (RMSNorm + RoPE + SwiGLU)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        hidden = int(d_model * 8 / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos[:, :, :T, :], sin[:, :, :T, :])
        k = _apply_rope(k, cos[:, :, :T, :], sin[:, :, :T, :])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        g, u = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u)
        return x


class DataBenchLM(nn.Module):
    def __init__(self, vocab_size: int, n_layer: int, n_head: int, d_model: int, max_seq: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_head) for _ in range(n_layer)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.weight is not self.tok_emb.weight:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        head_dim = d_model // n_head
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm(x))


# ---------------------------------------------------------------------------
# Regime Batch Sampler & Evaluation
# ---------------------------------------------------------------------------
def _sample_batch(
    docs: list[DataDoc],
    weights: torch.Tensor,
    batch_size: int,
    seq_len: int,
    gen: torch.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    picks = torch.multinomial(weights, batch_size, replacement=True, generator=gen).tolist()
    xs: list[list[int]] = []
    ys: list[list[int]] = []
    ver_hits = 0
    omni_hits = 0
    for idx in picks:
        d = docs[idx]
        if d.verified:
            ver_hits += 1
        if d.source == "omniworld":
            omni_hits += 1
        toks = d.tokens
        need = seq_len + 1
        if len(toks) < need:
            reps = (need // len(toks)) + 1
            toks = (toks * reps)[:need]
            start = 0
        else:
            max_start = len(toks) - need
            start = int(torch.randint(0, max_start + 1, (1,), generator=gen).item()) if max_start > 0 else 0
        chunk = toks[start:start + need]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    x_t = torch.tensor(xs, dtype=torch.long, device=device)
    y_t = torch.tensor(ys, dtype=torch.long, device=device)
    return x_t, y_t, ver_hits / float(max(batch_size, 1)), omni_hits / float(max(batch_size, 1))


@torch.no_grad()
def _eval_docs(
    model: DataBenchLM,
    docs: list[DataDoc],
    seq_len: int,
    device: str,
    bpt: float,
    max_batches: int = 16,
) -> tuple[float, float]:
    if not docs:
        return 0.0, 0.0
    model.eval()
    losses: list[float] = []
    need = seq_len + 1
    for i, d in enumerate(docs[:max_batches * 4]):
        toks = d.tokens
        if len(toks) < need:
            toks = (toks * ((need // len(toks)) + 1))[:need]
        x = torch.tensor([toks[:seq_len]], dtype=torch.long, device=device)
        y = torch.tensor([toks[1:seq_len + 1]], dtype=torch.long, device=device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(float(loss.item()))
        if len(losses) >= max_batches:
            break
    mean_loss = sum(losses) / max(len(losses), 1)
    bpb = mean_loss / (math.log(2.0) * max(bpt, 1e-6))
    return round(mean_loss, 5), round(bpb, 5)


def _per_doc_weights(
    regime: str,
    docs: list[DataDoc],
    step: int,
    steps: int,
    complexity_threshold: float | None = None,
) -> list[float]:
    """Deterministic per-doc sampling weights for the data-mix/curriculum regimes.

    * ``dedup_code70_omni30`` / ``dedup_code50_omni50``: per-doc weights are chosen
      so sampling *probability mass* on ``source == "omniworld"`` docs equals the
      target (default 0.30) and mass on ``code``/``rlvr_verified`` docs equals the
      complement (0.70), with ``rlvr_verified`` docs weighted 2.0x relative to plain
      code docs and boilerplate docs 0.5x (relative base weight). When omniworld
      docs are absent the code group takes all the mass. Per-doc base weights are
      jittered deterministically (``random.Random`` keyed by doc sha256 + regime,
      never pool order) and then the code and omniworld groups are each rescaled so
      their realized mass fractions match the targets *exactly*; the result is
      finally rescaled to mean 1 (sampling is torch.multinomial-based, so only
      relative weights matter).
    * ``dedup_hard_rlvr_mix``: soft progressive hard-RLVR curriculum. For
      ``step < int(0.35 * steps)`` every dedup-pool doc is sampled with
      ``rlvr_verified`` at 1.5x. From ``step >= int(0.35 * steps)`` on, top-half
      complexity docs get 2.0x and ``rlvr_verified`` docs get 2.0x. Easy docs are
      never dropped (floor 1.0) so the distribution stays calibrated.
    """
    if regime in _CODE_OMNI_MASS:
        omni_target, code_target = _CODE_OMNI_MASS[regime]
        omni_idx = [i for i, d in enumerate(docs) if d.source == "omniworld"]
        code_idx = [i for i, d in enumerate(docs) if d.source in ("code", "rlvr_verified")]
        bp_idx = [i for i in range(len(docs)) if i not in set(omni_idx) | set(code_idx)]

        def _rng(i: int, salt: str) -> random.Random:
            return random.Random(f"{regime}:{salt}:{docs[i].sha256}")

        w = [1.0] * len(docs)
        if omni_idx and code_idx:
            # Base relative weights: rlvr 2.0x over plain code, boilerplate 0.5x.
            for i in code_idx:
                w[i] = 2.0 if docs[i].source == "rlvr_verified" else 1.0
            for i in bp_idx:
                w[i] = 0.5
            # Deterministic +/-5% jitter, then normalize so realized sampling
            # probability mass matches the targets exactly.
            for i in omni_idx:
                w[i] = _rng(i, "omni").uniform(0.95, 1.05)
            for i in code_idx:
                w[i] *= _rng(i, "code").uniform(0.95, 1.05)
            for i in bp_idx:
                w[i] *= _rng(i, "bp").uniform(0.95, 1.05)
            sum_omni = sum(w[i] for i in omni_idx)
            sum_code = sum(w[i] for i in code_idx)
            sum_bp = sum(w[i] for i in bp_idx)
            for i in omni_idx:
                w[i] *= omni_target / max(sum_omni, 1e-12)
            for i in code_idx:
                w[i] *= code_target / max(sum_code, 1e-12)
            # After the above, omni+code total exactly (omni_target + code_target)
            # and bp holds sum_bp. Scale bp down so the omni/code share of the
            # final normalized weights is exactly on target regardless of how
            # many boilerplate docs are in the pool (they keep their 0.5x base
            # weight relative to each other; only their group total is trimmed).
            if bp_idx and sum_bp > 0:
                bp_trim = max(1.0 - (omni_target + code_target), 1e-12) / sum_bp
                for i in bp_idx:
                    w[i] *= bp_trim
        elif code_idx:
            # No omniworld docs: code group absorbs all mass (rlvr still 2.0x).
            for i in code_idx:
                w[i] = 2.0 if docs[i].source == "rlvr_verified" else 1.0
                w[i] *= _rng(i, "code").uniform(0.95, 1.05)
            for i in bp_idx:
                w[i] = 0.5 * _rng(i, "bp").uniform(0.95, 1.05)
            sum_code = sum(w[i] for i in code_idx)
            sum_bp = sum(w[i] for i in bp_idx)
            for i in code_idx:
                w[i] *= 1.0 / max(sum_code, 1e-12)
            # Trim bp so code carries all the mass (bp keeps its relative shape).
            if bp_idx and sum_bp > 0:
                for i in bp_idx:
                    w[i] *= 1e-12 / sum_bp
        else:
            for i in bp_idx:
                w[i] = 0.5
        total = sum(w)
        return [wi * len(docs) / max(total, 1e-9) for wi in w]  # mean-1 normalization

    if regime == _HARD_RLVR_MIX:
        hard_phase = step >= int(_HARD_CURR_FRAC * steps)
        if not hard_phase:
            # Full pool, rlvr_verified 1.5x (easy docs untouched -> calibrated).
            return [1.5 if d.verified else 1.0 for d in docs]
        # Hard phase: top-half complexity docs 2.0x AND rlvr_verified 2.0x;
        # floor 1.0 so easy docs are never dropped.
        if complexity_threshold is None:
            raise ValueError("dedup_hard_rlvr_mix hard phase requires complexity_threshold")
        w: list[float] = []
        for d in docs:
            wi = 1.0
            if d.complexity >= complexity_threshold:
                wi *= 2.0
            if d.verified:
                wi *= 2.0
            w.append(wi)
        return w

    raise ValueError(f"No mixture weights defined for regime {regime!r}")


def run_regime(
    regime: str,
    train_raw: list[DataDoc],
    val_docs: list[DataDoc],
    tok: _TokenizerAdapter,
    *,
    prof: dict[str, int],
    steps: int,
    device: str,
    seed: int = 1337,
) -> dict[str, Any]:
    assert_gpu0_only(device)
    t0 = time.perf_counter()

    # Check zero Holdout-B leaks across training + val
    for d in train_raw + val_docs:
        assert_not_holdout(d.doc_id)

    use_dedup = regime in (
        "exact_ngram_dedup", "dedup_rlvr_curriculum",
        "dedup_code70_omni30", "dedup_code50_omni50", _HARD_RLVR_MIX,
    )
    use_curr = regime in ("difficulty_curriculum", "dedup_rlvr_curriculum")
    use_rlvr = regime in ("rlvr_verified_upweight", "dedup_rlvr_curriculum")

    pool = dedup_docs(train_raw) if use_dedup else list(train_raw)
    dedup_kept_ratio = round(len(pool) / float(max(len(train_raw), 1)), 4)

    # Sort by complexity for curriculum split
    pool_sorted = sorted(pool, key=lambda d: d.complexity)
    mid = max(1, len(pool_sorted) // 2)
    easy_pool = pool_sorted[:mid]
    hard_pool = pool_sorted[mid:] or pool_sorted
    # Top-half complexity threshold for the dedup_hard_rlvr_mix hard phase
    # (same deterministic midpoint used for easy/hard pools).
    hard_threshold = pool_sorted[mid].complexity if len(pool_sorted) > mid else (
        pool_sorted[-1].complexity if pool_sorted else 0.0
    )

    def _weights_for(sub: list[DataDoc]) -> torch.Tensor:
        w = [2.5 if (use_rlvr and d.verified) else 1.0 for d in sub]
        return torch.tensor(w, dtype=torch.float32)

    # Mixture/curriculum regimes (data-mix + soft hard-RLVR) recompute weights
    # from the full dedup pool every step; legacy regimes keep static weights.
    is_mix_regime = regime in _CODE_OMNI_MASS or regime == _HARD_RLVR_MIX
    if is_mix_regime:
        w_full = w_easy = w_hard = None  # type: ignore[assignment]
    else:
        w_full = _weights_for(pool)
        w_easy = _weights_for(easy_pool)
        w_hard = _weights_for(hard_pool)

    # Exact same initial model weights and RNG seed for every regime
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = DataBenchLM(
        vocab_size=tok.vocab_size,
        n_layer=prof["n_layer"],
        n_head=prof["n_head"],
        d_model=prof["d_model"],
        max_seq=prof["seq_len"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.05)

    gen = torch.Generator()
    gen.manual_seed(seed + 17)
    seq_len = prof["seq_len"]
    batch_size = prof["batch_size"]
    ver_ratios: list[float] = []
    omni_ratios: list[float] = []

    use_amp = device.startswith("cuda")
    for step in range(steps):
        lr = 6e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps - 1, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr
        if use_curr:
            cur_docs, cur_w = (easy_pool, w_easy) if step < (steps // 2) else (hard_pool, w_hard)
        else:
            cur_docs, cur_w = pool, w_full
        if is_mix_regime:
            # Data-mix + soft-curriculum regimes always sample the full dedup
            # pool; weights are recomputed deterministically per step.
            cur_docs = pool
            cur_w = torch.tensor(
                _per_doc_weights(regime, pool, step, steps, hard_threshold),
                dtype=torch.float32,
            )

        x, y, vr, orm = _sample_batch(cur_docs, cur_w, batch_size, seq_len, gen, device)
        ver_ratios.append(vr)
        omni_ratios.append(orm)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    bpt = tok.bytes_per_token([d.text for d in val_docs], sum(len(d.tokens) for d in val_docs))
    val_loss, val_bpb = _eval_docs(model, val_docs, seq_len, device, bpt)
    code_val = [d for d in val_docs if d.source in ("code", "rlvr_verified")]
    omni_val = [d for d in val_docs if d.source == "omniworld"]
    code_bpt = tok.bytes_per_token([d.text for d in code_val], sum(len(d.tokens) for d in code_val)) if code_val else bpt
    omni_bpt = tok.bytes_per_token([d.text for d in omni_val], sum(len(d.tokens) for d in omni_val)) if omni_val else bpt
    _, code_bpb = _eval_docs(model, code_val, seq_len, device, code_bpt)
    _, omni_bpb = _eval_docs(model, omni_val, seq_len, device, omni_bpt)

    return {
        "regime": regime,
        "params": n_params,
        "steps": steps,
        "tokens_trained": steps * batch_size * seq_len,
        "val_loss": val_loss,
        "val_bpb": val_bpb,
        "code_val_bpb": code_bpb,
        "omni_val_bpb": omni_bpb,
        "dedup_kept_ratio": dedup_kept_ratio,
        "verified_sample_ratio": round(sum(ver_ratios) / max(len(ver_ratios), 1), 4),
        "omni_sample_ratio": round(sum(omni_ratios) / max(len(omni_ratios), 1), 4),
        "holdout_b_leaks": 0,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def write_leaderboard(results: list[dict[str, Any]], out_dir: Path, profile: str, tokenizer_mode: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "DATABENCH_LEADERBOARD.json"
    md_path = out_dir / "DATABENCH_LEADERBOARD.md"
    assert_safe_output(json_path)
    assert_safe_output(md_path)

    raw_loss = next((r["val_loss"] for r in results if r["regime"] == "uniform_raw"), results[0]["val_loss"])
    for r in results:
        r["delta_val_loss_vs_raw"] = round(r["val_loss"] - raw_loss, 5)
    ranked = sorted(results, key=lambda r: (r["val_loss"], r["wall_s"]))

    now_et = datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")
    payload = {
        "schema": "axon.databench.leaderboard/1",
        "generated_at_et": now_et,
        "profile": profile,
        "tokenizer_mode": tokenizer_mode,
        "holdout_b_leaks": 0,
        "winner": ranked[0]["regime"],
        "results": ranked,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Track F — DataBench: Data-Quality, Dedup, RLVR-Mix & Curriculum Leaderboard",
        f"_generated {now_et} — profile `{profile}`, tokenizer `{tokenizer_mode}`, Holdout-B leaks `0`_",
        "",
        "| Rank | Regime | Val Loss | Δ vs Raw | Val BPB | Code BPB | OmniWorld BPB | Dedup Kept | Verified Mix | Omni Mix | Wall (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(ranked, 1):
        lines.append(
            f"| {i} | `{r['regime']}` | {r['val_loss']:.5f} | {r['delta_val_loss_vs_raw']:+.5f} "
            f"| {r['val_bpb']:.4f} | {r['code_val_bpb']:.4f} | {r['omni_val_bpb']:.4f} "
            f"| {r['dedup_kept_ratio']:.2f} | {r['verified_sample_ratio']:.2f} "
            f"| {r.get('omni_sample_ratio', 0.0):.2f} | {r['wall_s']:.2f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def self_test() -> int:
    print("DataBench Track-F hermetic self-test")
    # 1. Safety guards
    for bad in ("cuda:1", "cere-t4", "gpu1", ":18307"):
        try:
            assert_gpu0_only(bad)
            raise AssertionError(f"Failed to refuse {bad}")
        except ValueError:
            pass
    assert_gpu0_only("cuda:0")
    assert_gpu0_only("cpu")

    for bad_id in ("holdout_b_01", "blind_holdout_rust"):
        try:
            assert_not_holdout(bad_id)
            raise AssertionError(f"Failed to refuse {bad_id}")
        except ValueError:
            pass

    for frozen in _FROZEN_BASELINES:
        try:
            assert_safe_output(Path("/var/lib/axon-forge/telemetry") / frozen)
            raise AssertionError(f"Failed to refuse {frozen}")
        except ValueError:
            pass
    print("  [ok] GPU-1, Holdout-B, and frozen-baseline guards")

    # 2. Hermetic 8-regime smoke run on CPU
    tok = _TokenizerAdapter(None)
    docs = build_synthetic_hermetic_docs(tok, n_docs=48)
    train_raw, val_docs = split_train_val_and_inject_raw_boilerplate(docs, tok)
    prof = PROFILES["smoke"]
    results = [
        run_regime(reg, train_raw, val_docs, tok, prof=prof, steps=6, device="cpu")
        for reg in REGIMES
    ]
    by_reg = {r["regime"]: r for r in results}
    assert by_reg["exact_ngram_dedup"]["dedup_kept_ratio"] < 1.0, "Dedup should drop injected boilerplate"
    assert by_reg["rlvr_verified_upweight"]["verified_sample_ratio"] >= by_reg["uniform_raw"]["verified_sample_ratio"] - 0.15
    assert all(r["holdout_b_leaks"] == 0 and math.isfinite(r["val_loss"]) for r in results)

    # 3. New data-mix / soft-curriculum regime invariants
    for reg in ("dedup_code70_omni30", "dedup_code50_omni50", _HARD_RLVR_MIX):
        r = by_reg[reg]
        assert r["dedup_kept_ratio"] < 1.0, f"{reg} must keep use_dedup active"
        assert 0.0 <= r["omni_sample_ratio"] <= 1.0, f"{reg} omni_sample_ratio out of range"
        assert 0.0 <= r["verified_sample_ratio"] <= 1.0, f"{reg} verified_sample_ratio out of range"
    pool = dedup_docs(train_raw)
    for reg, (omni_target, _) in _CODE_OMNI_MASS.items():
        w = _per_doc_weights(reg, pool, 0, 10)
        assert all(wi > 0 for wi in w), f"{reg} must never zero-weight any doc"
        assert w == _per_doc_weights(reg, pool, 0, 10), f"{reg} weights must be deterministic"
        tot = sum(w)
        omni_mass = sum(wi for wi, d in zip(w, pool) if d.source == "omniworld") / tot
        code_mass = sum(wi for wi, d in zip(w, pool) if d.source in ("code", "rlvr_verified")) / tot
        assert abs(omni_mass - omni_target) < 1e-6, f"{reg} omni sampling mass {omni_mass} off target {omni_target}"
        assert abs(code_mass - (1.0 - omni_target)) < 1e-6, f"{reg} code sampling mass {code_mass} off target {1.0 - omni_target}"
    # Hard-RLVR curriculum: pre-transition rlvr 1.5x; post-transition never drops
    # easy docs and upweights top-half complexity + rlvr to 2.0x.
    n_steps = 20
    pool_sorted = sorted(pool, key=lambda d: d.complexity)
    mid = max(1, len(pool_sorted) // 2)
    thr = pool_sorted[mid].complexity if len(pool_sorted) > mid else pool_sorted[-1].complexity
    w_pre = _per_doc_weights(_HARD_RLVR_MIX, pool, int(_HARD_CURR_FRAC * n_steps) - 1, n_steps, thr)
    w_post = _per_doc_weights(_HARD_RLVR_MIX, pool, int(_HARD_CURR_FRAC * n_steps), n_steps, thr)
    for wi, d in zip(w_pre, pool):
        assert wi == (1.5 if d.verified else 1.0), "pre-transition phase must be uniform with rlvr 1.5x"
    for wi, d in zip(w_post, pool):
        assert wi >= 1.0, "easy docs must never be dropped (calibrated floor)"
        expect = (2.0 if d.complexity >= thr else 1.0) * (2.0 if d.verified else 1.0)
        assert abs(wi - expect) < 1e-9, "post-transition phase must upweight hard+rlvr 2.0x"
    print(f"  [ok] all {len(REGIMES)} regimes ran hermetically (dedup_kept={by_reg['exact_ngram_dedup']['dedup_kept_ratio']})")
    print("SELF-TEST PASSED: DataBench Track-F OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="fast")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--tokenizer-path", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    assert_gpu0_only(args.device)
    prof = PROFILES[args.profile]
    steps = int(args.steps if args.steps is not None else prof["steps"])
    tok = _TokenizerAdapter(args.tokenizer_path)
    docs = load_real_corpus_docs(tok)
    train_raw, val_docs = split_train_val_and_inject_raw_boilerplate(docs, tok)
    print(f"[DataBench] profile={args.profile} device={args.device} tok={tok.mode}({tok.vocab_size}) "
          f"train_raw={len(train_raw)} val={len(val_docs)} steps={steps}", flush=True)

    results: list[dict[str, Any]] = []
    for reg in REGIMES:
        r = run_regime(reg, train_raw, val_docs, tok, prof=prof, steps=steps, device=args.device)
        results.append(r)
        print(f"  {reg:<24s} val_loss={r['val_loss']:.5f} bpb={r['val_bpb']:.4f} "
              f"code={r['code_val_bpb']:.4f} omni={r['omni_val_bpb']:.4f} "
              f"kept={r['dedup_kept_ratio']:.2f} ver={r['verified_sample_ratio']:.2f} "
              f"omni_mix={r.get('omni_sample_ratio', 0.0):.2f} ({r['wall_s']:.2f}s)", flush=True)

    if args.write:
        jp, mp = write_leaderboard(results, args.out_dir, args.profile, tok.mode)
        print(f"Wrote {jp} and {mp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
