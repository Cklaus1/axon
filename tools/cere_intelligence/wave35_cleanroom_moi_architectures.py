"""Wave 35 - clean-room Mixture-of-Intelligence (MoI) architecture references.

Everything here is pure NumPy + Python stdlib, fully deterministic, offline, and
side-effect free.  Nothing in this module talks to a network, a GPU, or a service.

Contents
--------
* ``H10PleNgramLayer``      - executable reference of a Layer-1 PLE N-gram conditional memory.
* ``H11DflyConfidenceHead`` - executable reference of a ``dfly`` speculative draft head with a
  ``confidence_head`` and a ``hidden_correction`` bridge, plus an ECE calibration verifier.
* ``CleanRoomModelBlueprint`` - exact derived parameter / FLOP / VRAM formulas for five blueprints.
* ``ByoeExpertComposer``    - Bring-Your-Own-Expert composition on a frozen base model.
* ``main``                  - CLI (``blueprints``, ``verify-h10``, ``verify-h11``, ``verify-byoe``).

Safety: heavy storage defaults live on the NAS, every timestamp is Eastern Time, and the
fail-closed validators hard-block the production GPU-1 endpoint, its systemd unit and the
production perf-baseline file.  Parameter counts for the blueprints are planning figures
derived from explicit formulas; they are not measurements of any released checkpoint.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import unquote
from zoneinfo import ZoneInfo

import numpy as np

__all__ = [
    "DEFAULT_INTELLIGENCE_LIBRARY_ROOT", "DEFAULT_HF_RESEARCH_ROOT", "ET_ZONE",
    "SafetyViolationError", "validate_non_prod_endpoint", "validate_writable_path", "now_et_str",
    "H10PleNgramLayer", "H11DflyConfidenceHead", "DflyForwardOutput", "CalibrationReport",
    "CleanRoomModelBlueprint", "get_cleanroom_blueprint", "list_cleanroom_blueprints",
    "build_blueprint_catalog", "ByoeExpertComposer", "FrozenBaseModel", "DomainExpertSpec",
    "ByoeCompositionResult", "ByoeCompositionError", "build_reference_byoe_suite", "main",
]

# --------------------------------------------------------------------------------------
# Storage roots (heavy artifacts live on the UGREEN NAS) and Eastern-Time helpers
# --------------------------------------------------------------------------------------
DEFAULT_INTELLIGENCE_LIBRARY_ROOT = Path("/mnt/nas/Models/cere-intelligence-library")
DEFAULT_HF_RESEARCH_ROOT = Path("/mnt/nas/Models/hf-research")

ET_ZONE = ZoneInfo("America/New_York")


def now_et_str() -> str:
    """Current Eastern Time as ``YYYY-MM-DD HH:MM:SS EST|EDT``."""
    return datetime.now(ET_ZONE).strftime("%Y-%m-%d %H:%M:%S %Z")


# --------------------------------------------------------------------------------------
# Fail-closed production safety validators
# --------------------------------------------------------------------------------------
PROD_GPU1_PORT = 18307
PROD_SERVICE_NAME = "cere-t4.service"
PROD_BASELINE_FILENAME = "axon_tools_perf_baseline.json"
_PROD_PORT_RE = re.compile(r"(?<!\d)0*%d(?!\d)" % PROD_GPU1_PORT)


class SafetyViolationError(RuntimeError):
    """Raised when an action would touch production GPU 1 or its protected files."""


def validate_non_prod_endpoint(endpoint: Any) -> str:
    """Return ``endpoint`` as text, or raise if it can address the production GPU-1 service.

    Blocks the production port in any host form (hostname, IPv4, bracketed or bare IPv6, URL,
    bare integer) and any mention of the production systemd unit.
    """
    text = str(endpoint).strip()
    normalized = unquote(unicodedata.normalize("NFKC", text))
    if _PROD_PORT_RE.search(normalized):
        raise SafetyViolationError(f"endpoint {text!r} targets production port {PROD_GPU1_PORT}; blocked")
    if PROD_SERVICE_NAME in normalized.lower():
        raise SafetyViolationError(f"endpoint {text!r} references {PROD_SERVICE_NAME}; blocked")
    return text


def validate_writable_path(path: Any) -> Path:
    """Return ``path`` as a ``Path`` or raise if writing there would touch protected prod state."""
    text = str(path)
    lowered = unquote(unicodedata.normalize("NFKC", text)).lower()
    if PROD_BASELINE_FILENAME in lowered:
        raise SafetyViolationError(f"write to {PROD_BASELINE_FILENAME} is blocked: {text!r}")
    if PROD_SERVICE_NAME in lowered:
        raise SafetyViolationError(f"write to {PROD_SERVICE_NAME} is blocked: {text!r}")
    return Path(text)


# --------------------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


_MASK32 = (1 << 32) - 1
_INT64_MAX = (1 << 63) - 1
_MIX_CONST = 0x45D9F3B


# --------------------------------------------------------------------------------------
# H10: Layer-1 PLE N-gram conditional memory
# --------------------------------------------------------------------------------------
def ple_ngram_parameter_count(d_model: int, d_mem: int, num_shards: int, buckets_per_shard: int,
                              conv_kernel_size: int = 4) -> dict[str, int]:
    """Exact parameter breakdown of one PLE N-gram layer (shared by the layer and blueprints)."""
    parts = {
        "shard_tables": num_shards * buckets_per_shard * d_mem,
        "w_q": d_model * d_mem,
        "w_k": d_mem * d_mem,
        "w_v": d_mem * d_mem,
        "qk_norm": 2 * d_mem,
        "depthwise_conv": d_mem * conv_kernel_size + d_mem,
        "w_out": d_mem * d_model,
        "residual_scale": 1,
    }
    parts["total"] = sum(parts.values())
    return parts


def ple_ngram_flop_count(batch_size: int, seq_len: int, d_model: int, d_mem: int, num_orders: int,
                         conv_kernel_size: int = 4) -> dict[str, int]:
    """Exact FLOPs (2 per multiply-accumulate) of one PLE N-gram layer forward pass.

    Table lookups and hashing are integer/memory work and are counted as zero FLOPs.
    RMSNorm costs 2 MACs per element (square-accumulate and scale) on each of Q and K.
    """
    n = batch_size * seq_len
    parts = {
        "ngram_aggregate": 2 * n * d_mem * num_orders,
        "w_q": 2 * n * d_model * d_mem,
        "w_k": 2 * n * d_mem * d_mem,
        "w_v": 2 * n * d_mem * d_mem,
        "qk_norm": 2 * (2 * 2 * n * d_mem),
        "gate_dot": 2 * n * d_mem,
        "gate_apply": 2 * n * d_mem,
        "depthwise_conv": 2 * n * d_mem * conv_kernel_size,
        "w_out": 2 * n * d_mem * d_model,
        "residual": 2 * n * d_model,
    }
    parts["total"] = sum(parts.values())
    return parts


@dataclass
class H10PleNgramLayer:
    """Executable NumPy reference of a Layer-1 PLE N-gram conditional memory block."""

    d_model: int = 64
    d_mem: int = 32
    num_shards: int = 4
    buckets_per_shard: int = 256
    ngram_orders: tuple[int, ...] = (2, 3, 4)
    conv_kernel_size: int = 4
    hash_multipliers: tuple[int, ...] = (1000003, 1000033, 1000037)
    seed: int = 0
    residual_scale: float = 1.0

    shard_tables: np.ndarray = field(init=False, repr=False)
    w_q: np.ndarray = field(init=False, repr=False)
    w_k: np.ndarray = field(init=False, repr=False)
    w_v: np.ndarray = field(init=False, repr=False)
    q_norm_weight: np.ndarray = field(init=False, repr=False)
    k_norm_weight: np.ndarray = field(init=False, repr=False)
    conv_weight: np.ndarray = field(init=False, repr=False)
    conv_bias: np.ndarray = field(init=False, repr=False)
    w_out: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.ngram_orders = tuple(int(o) for o in self.ngram_orders)
        self.hash_multipliers = tuple(int(m) for m in self.hash_multipliers)
        for name in ("d_model", "d_mem", "num_shards", "buckets_per_shard", "conv_kernel_size"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if not self.ngram_orders or any(o < 1 for o in self.ngram_orders):
            raise ValueError("ngram_orders must be non-empty positive integers")
        if len(self.hash_multipliers) != len(self.ngram_orders):
            raise ValueError("need exactly one hash multiplier per n-gram order")
        if len(set(self.hash_multipliers)) != len(self.hash_multipliers):
            raise ValueError("hash multipliers must be distinct")
        reduced = {m & _MASK32 for m in self.hash_multipliers}
        for m in self.hash_multipliers:
            if not (0 < m <= _INT64_MAX):
                raise ValueError("hash multipliers must be positive int64 values")
            if m % 2 == 0:
                raise ValueError("hash multipliers must be odd")
        if len(reduced) != len(self.hash_multipliers):
            raise ValueError("hash multipliers must be distinct modulo 2**32")
        rng = np.random.default_rng(self.seed)
        d, m, k = self.d_model, self.d_mem, self.conv_kernel_size
        self.shard_tables = rng.normal(0.0, 0.5, (self.num_shards, self.buckets_per_shard, m))
        self.w_q = rng.normal(0.0, 1.0 / math.sqrt(d), (d, m))
        self.w_k = rng.normal(0.0, 1.0 / math.sqrt(m), (m, m))
        self.w_v = rng.normal(0.0, 1.0 / math.sqrt(m), (m, m))
        self.q_norm_weight = np.ones(m)
        self.k_norm_weight = np.ones(m)
        self.conv_weight = rng.normal(0.0, 0.5, (m, k))
        self.conv_bias = rng.normal(0.0, 0.05, (m,))
        self.w_out = rng.normal(0.0, 1.0 / math.sqrt(m), (m, d))

    # ---- hashing ----------------------------------------------------------------------
    def compute_ngram_hashes(self, token_ids: np.ndarray) -> np.ndarray:
        """Causal rolling n-gram hashes, shape ``token_ids.shape + (len(ngram_orders),)``.

        Arithmetic is performed on ``uint64`` arrays that are masked to 32 bits after every
        step, so products never exceed 2**64 and no overflow can occur.  The hash at position
        ``t`` only reads ``token_ids[..., :t + 1]``; positions before the sequence start read a
        padding symbol.
        """
        toks = np.asarray(token_ids)
        if toks.ndim < 1 or not np.issubdtype(toks.dtype, np.integer):
            raise ValueError("token_ids must be an integer array with at least one axis")
        if toks.size and int(toks.min()) < 0:
            raise ValueError("token_ids must be non-negative")
        seq_len = toks.shape[-1]
        sym = (toks.astype(np.uint64) + np.uint64(1)) & np.uint64(_MASK32)
        mask = np.uint64(_MASK32)
        out = np.zeros(toks.shape + (len(self.ngram_orders),), dtype=np.int64)
        for oi, (order, mult) in enumerate(zip(self.ngram_orders, self.hash_multipliers)):
            mult32 = np.uint64(mult & _MASK32)
            pad = [(0, 0)] * (sym.ndim - 1) + [(order - 1, 0)]
            padded = np.pad(sym, pad, constant_values=0)
            h = np.full(toks.shape, order * 0x9E3779B1 & _MASK32, dtype=np.uint64)
            for j in range(order):
                h = ((h * mult32) & mask) + padded[..., j:j + seq_len]
                h = h & mask
            for shift in (16, 13):
                h = h ^ (h >> np.uint64(shift))
                h = (h * np.uint64(_MIX_CONST)) & mask
            h = h ^ (h >> np.uint64(15))
            out[..., oi] = h.astype(np.int64)
        return out

    def route(self, hashes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic shard / bucket routing of hash values."""
        shard = hashes % self.num_shards
        bucket = (hashes // self.num_shards) % self.buckets_per_shard
        return shard.astype(np.int64), bucket.astype(np.int64)

    def lookup_memory(self, token_ids: np.ndarray) -> np.ndarray:
        """Multi-shard table lookup, mean-aggregated across n-gram orders: ``(..., T, d_mem)``."""
        shard, bucket = self.route(self.compute_ngram_hashes(token_ids))
        return self.shard_tables[shard, bucket].mean(axis=-2)

    # ---- gating -----------------------------------------------------------------------
    def gate_memory(self, x: np.ndarray, memory: np.ndarray) -> dict[str, np.ndarray]:
        """Q/K RMSNorm gate.  Returns ``q_norm``, ``k_norm``, ``gate`` and ``gated`` (= gate * V)."""
        q = x @ self.w_q
        k = memory @ self.w_k
        v = memory @ self.w_v
        qn = _rmsnorm(q, self.q_norm_weight)
        kn = _rmsnorm(k, self.k_norm_weight)
        gate = _sigmoid(np.sum(qn * kn, axis=-1, keepdims=True) / math.sqrt(self.d_mem))
        return {"q_norm": qn, "k_norm": kn, "gate": gate, "gated": gate * v}

    # ---- causal depthwise conv --------------------------------------------------------
    def causal_depthwise_conv(self, u: np.ndarray) -> np.ndarray:
        """Depthwise causal conv along axis -2 with ``conv_weight`` ``(d_mem, K)`` + bias.

        ``out[t, c] = bias[c] + sum_j weight[c, j] * u[t - (K - 1) + j, c]`` with zero left padding,
        so tap ``K - 1`` multiplies the current position.
        """
        k = self.conv_kernel_size
        seq_len = u.shape[-2]
        pad = [(0, 0)] * (u.ndim - 2) + [(k - 1, 0), (0, 0)]
        padded = np.pad(u, pad)
        out = np.zeros_like(u) + self.conv_bias
        for j in range(k):
            out = out + padded[..., j:j + seq_len, :] * self.conv_weight[:, j]
        return out

    # ---- full forward -----------------------------------------------------------------
    def forward(self, x: np.ndarray, token_ids: np.ndarray) -> np.ndarray:
        """``out = x + residual_scale * (conv(gate * V) @ W_out)`` for ``x`` of shape ``(B, T, d_model)``."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x must have shape (B, T, {self.d_model})")
        toks = np.asarray(token_ids)
        if toks.shape != x.shape[:2]:
            raise ValueError("token_ids must have shape (B, T) matching x")
        memory = self.lookup_memory(toks)
        gated = self.gate_memory(x, memory)["gated"]
        conv_out = self.causal_depthwise_conv(gated)
        return x + self.residual_scale * (conv_out @ self.w_out)

    # ---- accounting -------------------------------------------------------------------
    def parameter_count(self) -> dict[str, int]:
        return ple_ngram_parameter_count(self.d_model, self.d_mem, self.num_shards,
                                         self.buckets_per_shard, self.conv_kernel_size)

    def flop_count(self, batch_size: int, seq_len: int) -> dict[str, int]:
        return ple_ngram_flop_count(batch_size, seq_len, self.d_model, self.d_mem,
                                    len(self.ngram_orders), self.conv_kernel_size)


# --------------------------------------------------------------------------------------
# H11: dfly speculative draft + confidence head + hidden-correction bridge
# --------------------------------------------------------------------------------------
def dfly_parameter_count(d_model: int, vocab_size: int, d_hidden: int) -> dict[str, int]:
    """Exact parameter breakdown of the dfly head (weights and biases)."""
    parts = {
        "draft_in": d_model * d_hidden + d_hidden,
        "draft_refine": d_hidden * d_hidden + d_hidden,
        "draft_vocab_head": d_hidden * vocab_size + vocab_size,
        "confidence_head": (d_model + d_hidden) * d_hidden + d_hidden + d_hidden + 1,
        "hidden_correction": (d_model + d_hidden + 1) * d_model + d_model + d_hidden * d_model + d_model,
    }
    parts["total"] = sum(parts.values())
    return parts


def dfly_flop_count(batch_size: int, seq_len: int, d_model: int, vocab_size: int, d_hidden: int,
                    num_draft_steps: int) -> dict[str, int]:
    """Exact FLOPs (2 per MAC) of one dfly forward pass (matrix products only)."""
    n = batch_size * seq_len
    parts = {
        "draft_in": 2 * n * d_model * d_hidden,
        "draft_refine": 2 * n * num_draft_steps * d_hidden * d_hidden,
        "draft_vocab_head": 2 * n * d_hidden * vocab_size,
        "confidence_head": 2 * n * ((d_model + d_hidden) * d_hidden + d_hidden),
        "hidden_correction": 2 * n * ((d_model + d_hidden + 1) * d_model + d_hidden * d_model),
    }
    parts["total"] = sum(parts.values())
    return parts


@dataclass
class DflyForwardOutput:
    draft_logits: np.ndarray
    draft_tokens: np.ndarray
    confidence_scores: np.ndarray
    corrected_hidden: np.ndarray
    draft_hidden: np.ndarray
    correction_gate: np.ndarray


@dataclass
class CalibrationReport:
    num_samples: int
    num_bins: int
    overall_acceptance_rate: float
    thresholded_acceptance_rate: float
    thresholded_coverage: float
    expected_draft_speedup: float
    brier_score: float
    ece: float
    max_ece: float
    confidence_threshold: float
    bin_counts: list[int]
    bin_accuracy: list[float]
    bin_confidence: list[float]
    calibration_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class H11DflyConfidenceHead:
    """Executable NumPy reference of the dfly draft + confidence + hidden-correction bridge."""

    d_model: int = 32
    vocab_size: int = 128
    d_hidden: int = 32
    num_draft_steps: int = 3
    seed: int = 0
    draft_cost_ratio: float = 0.05

    def __post_init__(self) -> None:
        for name in ("d_model", "vocab_size", "d_hidden", "num_draft_steps"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        rng = np.random.default_rng(self.seed)
        dm, dh, v = self.d_model, self.d_hidden, self.vocab_size

        def mat(i: int, o: int) -> np.ndarray:
            return rng.normal(0.0, 1.0 / math.sqrt(i), (i, o))

        self.w_in, self.b_in = mat(dm, dh), rng.normal(0.0, 0.05, dh)
        self.w_ref, self.b_ref = mat(dh, dh), rng.normal(0.0, 0.05, dh)
        self.w_vocab, self.b_vocab = mat(dh, v), rng.normal(0.0, 0.05, v)
        self.w_c1, self.b_c1 = mat(dm + dh, dh), rng.normal(0.0, 0.05, dh)
        self.w_c2, self.b_c2 = mat(dh, 1), rng.normal(0.0, 0.05, 1)
        self.w_gate, self.b_gate = mat(dm + dh + 1, dm), rng.normal(0.0, 0.05, dm)
        self.w_corr, self.b_corr = mat(dh, dm), rng.normal(0.0, 0.05, dm)

    def _arrays(self) -> list[np.ndarray]:
        return [self.w_in, self.b_in, self.w_ref, self.b_ref, self.w_vocab, self.b_vocab, self.w_c1,
                self.b_c1, self.w_c2, self.b_c2, self.w_gate, self.b_gate, self.w_corr, self.b_corr]

    def forward(self, hidden_states: np.ndarray, draft_token_embeds: np.ndarray | None = None) -> DflyForwardOutput:
        h = np.asarray(hidden_states, dtype=np.float64)
        if h.ndim != 3 or h.shape[-1] != self.d_model:
            raise ValueError(f"hidden_states must have shape (B, T, {self.d_model})")
        h_in = h
        if draft_token_embeds is not None:
            e = np.asarray(draft_token_embeds, dtype=np.float64)
            if e.shape != h.shape:
                raise ValueError("draft_token_embeds must match hidden_states shape")
            h_in = h + e
        z0 = np.tanh(h_in @ self.w_in + self.b_in)
        z = z0
        for _ in range(self.num_draft_steps):
            z = np.tanh(z @ self.w_ref + self.b_ref + z0)
        logits = z @ self.w_vocab + self.b_vocab
        tokens = np.argmax(logits, axis=-1)
        conf_hidden = np.tanh(np.concatenate([h, z], axis=-1) @ self.w_c1 + self.b_c1)
        conf_logit = np.clip((conf_hidden @ self.w_c2 + self.b_c2)[..., 0], -30.0, 30.0)
        conf = _sigmoid(conf_logit)
        gate_in = np.concatenate([h, z, conf[..., None]], axis=-1)
        gate = _sigmoid(gate_in @ self.w_gate + self.b_gate)
        corrected = h + gate * (z @ self.w_corr + self.b_corr)
        return DflyForwardOutput(logits, tokens, conf, corrected, z, gate)

    def verify_acceptance_and_calibration(self, confidences: Any, accepted: Any, num_bins: int = 10,
                                          confidence_threshold: float = 0.5,
                                          max_ece: float = 0.05) -> CalibrationReport:
        conf = np.asarray(confidences, dtype=np.float64).ravel()
        acc = np.asarray(accepted, dtype=np.float64).ravel()
        if conf.shape != acc.shape or conf.size == 0:
            raise ValueError("confidences and accepted must be non-empty and the same size")
        if not np.all(np.isfinite(conf)):
            raise ValueError("confidences must be finite")
        if conf.min() < 0.0 or conf.max() > 1.0:
            raise ValueError("confidences must lie in [0, 1]")
        if not np.all((acc == 0.0) | (acc == 1.0)):
            raise ValueError("accepted must be boolean / 0-1 valued")
        if num_bins < 1:
            raise ValueError("num_bins must be >= 1")
        n = conf.size
        idx = np.minimum((conf * num_bins).astype(np.int64), num_bins - 1)
        counts, bin_acc, bin_conf = [], [], []
        ece = 0.0
        for b in range(num_bins):
            sel = idx == b
            c = int(sel.sum())
            counts.append(c)
            if c == 0:
                bin_acc.append(0.0)
                bin_conf.append(0.0)
                continue
            a, cf = float(acc[sel].mean()), float(conf[sel].mean())
            bin_acc.append(a)
            bin_conf.append(cf)
            ece += c / n * abs(a - cf)
        mask = conf >= confidence_threshold
        coverage = float(mask.mean())
        thr_acc = float(acc[mask].mean()) if mask.any() else 0.0
        speedup = self.expected_speedup(thr_acc) if mask.any() else 1.0
        return CalibrationReport(
            num_samples=int(n), num_bins=int(num_bins), overall_acceptance_rate=float(acc.mean()),
            thresholded_acceptance_rate=thr_acc, thresholded_coverage=coverage,
            expected_draft_speedup=float(speedup), brier_score=float(np.mean((conf - acc) ** 2)),
            ece=float(ece), max_ece=float(max_ece), confidence_threshold=float(confidence_threshold),
            bin_counts=counts, bin_accuracy=bin_acc, bin_confidence=bin_conf,
            calibration_passed=bool(ece <= max_ece))

    def expected_speedup(self, acceptance_rate: float) -> float:
        """Speculative-decoding speedup: ``E[tokens per verify] / (1 + k * draft_cost_ratio)``."""
        k = self.num_draft_steps
        a = float(acceptance_rate)
        tokens = (k + 1.0) if a >= 1.0 else (1.0 - a ** (k + 1)) / (1.0 - a)
        return tokens / (1.0 + k * self.draft_cost_ratio)

    def parameter_count(self) -> dict[str, int]:
        return dfly_parameter_count(self.d_model, self.vocab_size, self.d_hidden)

    def flop_count(self, batch_size: int, seq_len: int) -> dict[str, int]:
        return dfly_flop_count(batch_size, seq_len, self.d_model, self.vocab_size, self.d_hidden,
                               self.num_draft_steps)


# --------------------------------------------------------------------------------------
# Clean-room model blueprints (exact derived formulas)
# --------------------------------------------------------------------------------------
_GIB = float(1 << 30)
_DTYPE_BYTES = {"bf16": 2.0, "fp8": 1.0, "nvfp4": 0.5625}  # nvfp4 = 4 bit + one fp8 scale per 16


@dataclass(frozen=True)
class CleanRoomModelBlueprint:
    """Architecture hyper-parameters plus exact derived parameter / FLOP / memory formulas.

    Layer layout: when ``kda_per_block > 0`` every block of ``kda_per_block + 1`` layers holds
    ``kda_per_block`` KDA (delta-rule linear attention) layers followed by one full-attention
    layer (3:1 for ``kda_per_block=3``).  FFN layers are MoE (routed + shared experts) when
    ``moe_num_experts > 0`` except the first ``moe_first_dense_layers`` dense layers.
    """

    name: str
    description: str
    vocab_size: int
    d_model: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    ffn_dim: int
    kda_per_block: int = 0
    kda_conv_kernel: int = 4
    kda_gate_rank: int = 64
    hc_streams: int = 1
    ple_layers: int = 0
    ple_d_mem: int = 0
    ple_shards: int = 0
    ple_buckets: int = 0
    ple_orders: int = 3
    moe_num_experts: int = 0
    moe_top_k: int = 0
    moe_expert_ffn_dim: int = 0
    moe_shared_experts: int = 0
    moe_shared_ffn_dim: int = 0
    moe_first_dense_layers: int = 0
    dfly_d_hidden: int = 0
    dfly_num_draft_steps: int = 3
    abi_d: int = 0
    abi_layers: int = 0
    abi_source_types: int = 4
    tie_embeddings: bool = True
    features: tuple[str, ...] = ()

    # ---- layout -----------------------------------------------------------------------
    @property
    def num_kda_layers(self) -> int:
        if self.kda_per_block <= 0:
            return 0
        block = self.kda_per_block + 1
        return (self.num_layers // block) * self.kda_per_block + min(self.num_layers % block, self.kda_per_block)

    @property
    def num_full_attn_layers(self) -> int:
        return self.num_layers - self.num_kda_layers

    @property
    def num_moe_layers(self) -> int:
        return max(0, self.num_layers - self.moe_first_dense_layers) if self.moe_num_experts > 0 else 0

    @property
    def num_dense_ffn_layers(self) -> int:
        return self.num_layers - self.num_moe_layers

    @property
    def expert_active_fraction(self) -> float:
        return self.moe_top_k / self.moe_num_experts if self.moe_num_experts else 1.0

    @property
    def has_dfly(self) -> bool:
        return self.dfly_d_hidden > 0

    @property
    def has_tkg_url_abi(self) -> bool:
        return self.abi_d > 0 and self.abi_layers > 0

    # ---- parameters -------------------------------------------------------------------
    def _full_attn_params(self) -> int:
        d, h, kv, hd = self.d_model, self.num_heads, self.num_kv_heads, self.head_dim
        return d * h * hd + 2 * d * kv * hd + h * hd * d + 2 * hd

    def _kda_params(self) -> int:
        d, h, hd = self.d_model, self.num_heads, self.head_dim
        width = h * hd
        return (3 * d * width + 3 * width * self.kda_conv_kernel + d * self.kda_gate_rank
                + self.kda_gate_rank * width + d * h + d * width + hd + width * d)

    def _hc_params(self) -> int:
        if self.hc_streams <= 1:
            return 0
        n = self.hc_streams
        return self.num_layers * 2 * (self.d_model + 1) * (n * n + 2 * n)

    def _ple_params(self) -> int:
        if self.ple_layers <= 0:
            return 0
        return self.ple_layers * ple_ngram_parameter_count(
            self.d_model, self.ple_d_mem, self.ple_shards, self.ple_buckets)["total"]

    def _ffn_params(self) -> tuple[int, int]:
        d = self.d_model
        dense = self.num_dense_ffn_layers * 3 * d * self.ffn_dim
        if not self.moe_num_experts:
            return dense, dense
        shared = self.moe_shared_experts * 3 * d * self.moe_shared_ffn_dim
        router = d * self.moe_num_experts
        per_expert = 3 * d * self.moe_expert_ffn_dim
        total = dense + self.num_moe_layers * (router + self.moe_num_experts * per_expert + shared)
        active = dense + self.num_moe_layers * (router + self.moe_top_k * per_expert + shared)
        return total, active

    def _dfly_params(self) -> int:
        if not self.has_dfly:
            return 0
        return dfly_parameter_count(self.d_model, self.vocab_size, self.dfly_d_hidden)["total"]

    def _abi_params(self) -> int:
        if not self.has_tkg_url_abi:
            return 0
        d, a = self.d_model, self.abi_d
        per_layer = d * a + a * a + a * a + a * d + 1
        return self.abi_layers * per_layer + self.abi_source_types * a

    def _norm_params(self) -> int:
        return (2 * self.num_layers + 1) * self.d_model

    def _lm_head_params(self) -> int:
        return 0 if self.tie_embeddings else self.vocab_size * self.d_model

    def param_breakdown(self) -> dict[str, float | int]:
        ffn_total, ffn_active = self._ffn_params()
        parts: dict[str, float | int] = {
            "embedding": self.vocab_size * self.d_model,
            "attention_kda": (self.num_full_attn_layers * self._full_attn_params()
                              + self.num_kda_layers * self._kda_params()),
            "hyper_connections": self._hc_params(),
            "ple_ngram": self._ple_params(),
            "ffn_moe_total": ffn_total,
            "ffn_moe_active": ffn_active,
            "dfly_head": self._dfly_params(),
            "tkg_url_abi": self._abi_params(),
            "norms_and_lm_head": self._norm_params() + self._lm_head_params(),
        }
        total = sum(v for k, v in parts.items() if k != "ffn_moe_active")
        active = total - ffn_total + ffn_active
        parts["total_params"] = total
        parts["active_params"] = active
        parts["active_ratio"] = active / total
        return parts

    def total_params(self) -> int:
        return int(self.param_breakdown()["total_params"])

    def active_params(self) -> int:
        return int(self.param_breakdown()["active_params"])

    # ---- FLOPs ------------------------------------------------------------------------
    def active_non_embed_params(self) -> int:
        """Active parameters that execute as matmuls per token.

        Attention, hyper-connections, active FFN, norms, TKG/URL ABI and the LM-head matmul
        (``vocab * d_model`` whether tied or not).  Embedding rows, PLE shard lookups and the dfly
        head are excluded here and accounted for separately.
        """
        p = self.param_breakdown()
        return int(p["attention_kda"] + p["hyper_connections"] + p["ffn_moe_active"] + self._norm_params()
                   + p["tkg_url_abi"] + self.vocab_size * self.d_model)

    def active_flops_per_token(self, seq_len: int = 4096) -> dict[str, int]:
        """``2 * active_non_embed_params + attn_kda_seq_flops + ple_flops + dfly_flops``."""
        hd_width = self.num_heads * self.head_dim
        full_seq = self.num_full_attn_layers * 4 * seq_len * hd_width
        kda_state = self.num_kda_layers * 6 * self.num_heads * self.head_dim * self.head_dim
        ple = self.ple_layers * ple_ngram_flop_count(
            1, 1, self.d_model, self.ple_d_mem, self.ple_orders)["total"] if self.ple_layers else 0
        dfly = dfly_flop_count(1, 1, self.d_model, self.vocab_size, self.dfly_d_hidden,
                               self.dfly_num_draft_steps)["total"] if self.has_dfly else 0
        parts = {
            "matmul_flops": 2 * self.active_non_embed_params(),
            "attn_full_seq_flops": full_seq,
            "attn_kda_state_flops": kda_state,
            "attn_kda_seq_flops": full_seq + kda_state,
            "ple_flops": ple,
            "dfly_flops": dfly,
        }
        parts["total_flops_per_token"] = parts["matmul_flops"] + parts["attn_kda_seq_flops"] + ple + dfly
        return parts

    # ---- memory -----------------------------------------------------------------------
    def vram_estimate_gb(self, batch_size: int = 1, seq_len: int = 4096, weight_dtype: str = "bf16",
                         kv_dtype: str = "bf16") -> dict[str, float]:
        """Weights + KV cache + KDA recurrent state + activations, in GiB (2**30 bytes)."""
        for dt in (weight_dtype, kv_dtype):
            if dt not in _DTYPE_BYTES:
                raise ValueError(f"unsupported dtype {dt!r}; choose from {sorted(_DTYPE_BYTES)}")
        wb, kb = _DTYPE_BYTES[weight_dtype], _DTYPE_BYTES[kv_dtype]
        weights = self.total_params() * wb
        kv = self.num_full_attn_layers * 2 * batch_size * seq_len * self.num_kv_heads * self.head_dim * kb
        state = self.num_kda_layers * batch_size * self.num_heads * self.head_dim * self.head_dim * kb
        act = batch_size * seq_len * self.d_model * max(1, self.hc_streams) * 2.0 * 4.0 + batch_size * self.vocab_size * 4.0
        return {
            "weights_gb": weights / _GIB,
            "kv_cache_gb": kv / _GIB,
            "kda_state_gb": state / _GIB,
            "activations_gb": act / _GIB,
            "total_gb": (weights + kv + state + act) / _GIB,
        }

    def summary(self) -> dict[str, Any]:
        p = self.param_breakdown()
        return {
            "name": self.name, "description": self.description, "features": list(self.features),
            "layout": {"num_layers": self.num_layers, "kda_layers": self.num_kda_layers,
                       "full_attn_layers": self.num_full_attn_layers, "moe_layers": self.num_moe_layers,
                       "experts": f"{self.moe_top_k}/{self.moe_num_experts}" if self.moe_num_experts else "dense",
                       "expert_active_fraction": self.expert_active_fraction},
            "params": p,
            "active_flops_per_token_4096": self.active_flops_per_token(4096),
            "vram_gb_bf16_b1_4096": self.vram_estimate_gb(1, 4096, "bf16", "bf16"),
        }


def _build_registry() -> dict[str, CleanRoomModelBlueprint]:
    h10 = CleanRoomModelBlueprint(
        name="H10-500M", description="~500M dense + Layer-1 PLE N-gram conditional memory",
        vocab_size=65536, d_model=1280, num_layers=24, num_heads=16, num_kv_heads=4, head_dim=80,
        ffn_dim=2688, ple_layers=1, ple_d_mem=512, ple_shards=8, ple_buckets=16384,
        features=("dense", "layer1_ple_ngram"))
    h11 = CleanRoomModelBlueprint(
        name="H11-500M", description="~500M dense + post-pretrain dfly speculative draft, confidence_head and hidden_correction",
        vocab_size=65536, d_model=1280, num_layers=24, num_heads=16, num_kv_heads=4, head_dim=80,
        ffn_dim=2816, dfly_d_hidden=768, dfly_num_draft_steps=3,
        features=("dense", "dfly", "confidence_head", "hidden_correction"))
    cere13 = CleanRoomModelBlueprint(
        name="CERE-1.3B-v1", description="~1.3B hybrid 3:1 KDA + full attention + hyper-connections + Layer-1 PLE",
        vocab_size=65536, d_model=2048, num_layers=24, num_heads=16, num_kv_heads=4, head_dim=128,
        ffn_dim=4352, kda_per_block=3, hc_streams=4, ple_layers=1, ple_d_mem=512, ple_shards=8,
        ple_buckets=16384, features=("kda_3_1", "hyper_connections", "layer1_ple_ngram"))
    emo = CleanRoomModelBlueprint(
        name="EMO-CodeMath-2.6B", description="~2.6B MoE, 16/128 = 12.5% active experts + shared expert",
        vocab_size=65536, d_model=1536, num_layers=16, num_heads=12, num_kv_heads=4, head_dim=128,
        ffn_dim=4096, moe_num_experts=128, moe_top_k=16, moe_expert_ffn_dim=264, moe_shared_experts=1,
        moe_shared_ffn_dim=1024, moe_first_dense_layers=1, features=("moe_16_of_128", "shared_expert"))
    moi = CleanRoomModelBlueprint(
        name="CERE-3B-MoI-v1",
        description=("~3B native Mixture-of-Intelligence: 3:1 KDA + HC + Layer-1 PLE + 12.5% EMO experts (16/128) "
                     "+ dfly confidence head + external TKG/URL ABI"),
        vocab_size=65536, d_model=1536, num_layers=16, num_heads=12, num_kv_heads=4, head_dim=128,
        ffn_dim=4096, kda_per_block=3, hc_streams=4, ple_layers=1, ple_d_mem=512, ple_shards=8,
        ple_buckets=16384, moe_num_experts=128, moe_top_k=16, moe_expert_ffn_dim=280, moe_shared_experts=1,
        moe_shared_ffn_dim=1024, moe_first_dense_layers=1, dfly_d_hidden=512, dfly_num_draft_steps=3,
        abi_d=512, abi_layers=4, abi_source_types=4,
        features=("kda_3_1", "hyper_connections", "layer1_ple_ngram", "emo_experts_16_of_128",
                  "dfly_confidence_head", "external_tkg_url_abi"))
    return {b.name: b for b in (h10, h11, cere13, emo, moi)}


_BLUEPRINTS = _build_registry()


def list_cleanroom_blueprints() -> list[str]:
    return list(_BLUEPRINTS)


def get_cleanroom_blueprint(name: str) -> CleanRoomModelBlueprint:
    if name in _BLUEPRINTS:
        return _BLUEPRINTS[name]
    folded = {k.lower(): v for k, v in _BLUEPRINTS.items()}
    if name.lower() in folded:
        return folded[name.lower()]
    raise KeyError(f"unknown blueprint {name!r}; known: {list_cleanroom_blueprints()}")


def build_blueprint_catalog() -> dict[str, dict[str, Any]]:
    return {name: bp.summary() for name, bp in _BLUEPRINTS.items()}


# --------------------------------------------------------------------------------------
# BYOE: Bring-Your-Own-Expert composition on a frozen base
# --------------------------------------------------------------------------------------
class ByoeCompositionError(ValueError):
    """Raised for invalid expert registration / composition requests."""


def _hash_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        c = np.ascontiguousarray(a)
        h.update(str(c.shape).encode())
        h.update(str(c.dtype).encode())
        h.update(c.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class FrozenBaseModel:
    """Immutable base: read-only weights plus a content fingerprint taken at construction."""

    w_base: np.ndarray
    fingerprint: str = ""

    def __post_init__(self) -> None:
        w = np.array(self.w_base, dtype=np.float64, copy=True)
        w.setflags(write=False)
        object.__setattr__(self, "w_base", w)
        object.__setattr__(self, "fingerprint", _hash_arrays(w))

    @property
    def d_model(self) -> int:
        return int(self.w_base.shape[0])

    def weight_hash(self) -> str:
        return _hash_arrays(self.w_base)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w_base


@dataclass(frozen=True)
class DomainExpertSpec:
    domain: str
    router_key: np.ndarray
    w_up: np.ndarray
    w_down: np.ndarray
    standalone_score: float
    base_fingerprint: str

    def delta(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(x @ self.w_up, 0.0) @ self.w_down


@dataclass
class ByoeCompositionResult:
    domains: list[str]
    interference_matrix: dict[str, dict[str, float]]
    output_perturbation_matrix: dict[str, dict[str, float]]
    per_domain_degradation_pct: dict[str, float]
    max_cross_domain_degradation_pct: float
    max_degradation_pct: float
    base_fingerprint_before: str
    base_fingerprint_after: str
    base_weights_unchanged: bool
    passed: bool
    generated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class ByoeExpertComposer:
    """Composes independently trained experts on a frozen base via cosine-softmax routing."""

    def __init__(self, base: FrozenBaseModel, d_expert: int):
        self.base = base
        self.d_model = base.d_model
        self.d_expert = int(d_expert)
        self.experts: dict[str, DomainExpertSpec] = {}

    def register_expert(self, spec: DomainExpertSpec) -> None:
        if spec.base_fingerprint != self.base.fingerprint:
            raise ByoeCompositionError(f"expert {spec.domain!r} was not trained against this frozen base")
        if spec.domain in self.experts:
            raise ByoeCompositionError(f"duplicate expert domain {spec.domain!r}")
        if spec.router_key.shape != (self.d_model,):
            raise ByoeCompositionError("router_key must have shape (d_model,)")
        if not np.all(np.isfinite(spec.router_key)) or float(np.linalg.norm(spec.router_key)) <= 1e-12:
            raise ByoeCompositionError("router_key must be finite with positive norm")
        if spec.w_up.shape != (self.d_model, self.d_expert) or spec.w_down.shape != (self.d_expert, self.d_model):
            raise ByoeCompositionError("expert weights have the wrong shape")
        if not float(spec.standalone_score) > 0.0:
            raise ByoeCompositionError("standalone_score must be positive")
        self.experts[spec.domain] = spec

    def routing_weights(self, x: np.ndarray, temperature: float = 0.05) -> np.ndarray:
        """Softmax over cosine similarity to each router key: ``(N, num_experts)`` in registry order."""
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ByoeCompositionError("routing temperature must be finite and positive")
        keys = np.stack([e.router_key for e in self.experts.values()])
        keys = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12)
        xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        logits = (xn @ keys.T) / temperature
        logits = logits - logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        return w / w.sum(axis=1, keepdims=True)

    def compose_and_validate(self, domain_probe_inputs: Mapping[str, np.ndarray],
                             max_degradation_pct: float = 1.0,
                             routing_temperature: float = 0.05) -> ByoeCompositionResult:
        if len(self.experts) < 2:
            raise ByoeCompositionError("need at least two experts to compose")
        domains = list(self.experts)
        missing = [d for d in domains if d not in domain_probe_inputs]
        if missing:
            raise ByoeCompositionError(f"missing probe inputs for {missing}")
        before = self.base.weight_hash()
        leak: dict[str, dict[str, float]] = {}
        perturb: dict[str, dict[str, float]] = {}
        degr: dict[str, float] = {}
        for di in domains:
            x = np.asarray(domain_probe_inputs[di], dtype=np.float64)
            if x.ndim != 2 or x.shape[1] != self.d_model:
                raise ByoeCompositionError("probe inputs must have shape (N, d_model)")
            base_out = self.base.forward(x)
            deltas = {dj: self.experts[dj].delta(x) for dj in domains}
            standalone = base_out + deltas[di]
            weights = self.routing_weights(x, routing_temperature)
            composed = base_out + sum(weights[:, j:j + 1] * deltas[dj] for j, dj in enumerate(domains))
            s_norm = np.maximum(np.linalg.norm(standalone, axis=1), 1e-12)
            rel_err = float(np.mean(np.linalg.norm(composed - standalone, axis=1) / s_norm))
            leak[di], perturb[di] = {}, {}
            for j, dj in enumerate(domains):
                if dj == di:
                    leak[di][dj] = 0.0
                    perturb[di][dj] = 0.0
                    continue
                leak[di][dj] = float(weights[:, j].mean())
                perturb[di][dj] = float(np.mean(np.linalg.norm(weights[:, j:j + 1] * deltas[dj], axis=1) / s_norm))
            standalone_q = float(self.experts[di].standalone_score)
            composed_q = standalone_q * (1.0 - min(1.0, rel_err))
            degr[di] = max(0.0, (standalone_q - composed_q) / standalone_q * 100.0)
        after = self.base.weight_hash()
        unchanged = before == after == self.base.fingerprint
        worst = max(degr.values())
        return ByoeCompositionResult(
            domains=domains, interference_matrix=leak, output_perturbation_matrix=perturb,
            per_domain_degradation_pct=degr, max_cross_domain_degradation_pct=worst,
            max_degradation_pct=float(max_degradation_pct), base_fingerprint_before=before,
            base_fingerprint_after=after, base_weights_unchanged=unchanged,
            passed=bool(worst < max_degradation_pct and unchanged), generated_at_et=now_et_str())


def build_reference_byoe_suite(seed: int = 42, orthogonal: bool = True, d_model: int = 32,
                               d_expert: int = 16, probes_per_domain: int = 8
                               ) -> tuple[ByoeExpertComposer, dict[str, np.ndarray]]:
    """Rust / Math / History experts on a frozen base.

    ``orthogonal=True``: router keys are orthonormal, so routing is domain-pure.
    ``orthogonal=False``: the Math key nearly coincides with the Rust key, so routing is shared
    and cross-domain degradation is far above 1%.
    """
    rng = np.random.default_rng(seed)
    base = FrozenBaseModel(rng.normal(0.0, 1.0 / math.sqrt(d_model), (d_model, d_model)))
    q, _ = np.linalg.qr(rng.normal(size=(d_model, 3)))
    keys = {"Rust": q[:, 0].copy(), "Math": q[:, 1].copy(), "History": q[:, 2].copy()}
    if not orthogonal:
        keys["Math"] = keys["Rust"] + 0.02 * q[:, 1]
    composer = ByoeExpertComposer(base, d_expert)
    probes: dict[str, np.ndarray] = {}
    scores = {"Rust": 0.91, "Math": 0.88, "History": 0.93}
    for i, domain in enumerate(keys):
        erng = np.random.default_rng(seed + 1000 * (i + 1))
        composer.register_expert(DomainExpertSpec(
            domain=domain, router_key=keys[domain],
            w_up=erng.normal(0.0, 1.0 / math.sqrt(d_model), (d_model, d_expert)),
            w_down=erng.normal(0.0, 1.0 / math.sqrt(d_expert), (d_expert, d_model)),
            standalone_score=scores[domain], base_fingerprint=base.fingerprint))
        prng = np.random.default_rng(seed + 7 + i)
        probes[domain] = 3.0 * q[:, i][None, :] + 0.05 * prng.normal(size=(probes_per_domain, d_model))
    return composer, probes


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")


def _emit(payload: dict[str, Any], output: str | None) -> None:
    payload = {"generated_at_et": now_et_str(), **payload}
    text = json.dumps(_jsonable(payload), indent=2, sort_keys=True)
    if output:
        out_path = validate_writable_path(output)
        if out_path.suffix.lower() in _WEIGHT_FILE_SUFFIXES:
            raise SafetyViolationError(f"refusing to write report to weight file path: {out_path}")
        if out_path.exists():
            raise SafetyViolationError(f"refusing to overwrite existing output file: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)


def _verify_h10(seed: int) -> dict[str, Any]:
    layer = H10PleNgramLayer(seed=seed)
    rng = np.random.default_rng(seed)
    b, t = 2, 16
    x = rng.normal(size=(b, t, layer.d_model))
    toks = rng.integers(0, 50000, size=(b, t))
    base = layer.forward(x, toks)
    x2, toks2 = x.copy(), toks.copy()
    cut = t // 2
    x2[:, cut:] += 1.0
    toks2[:, cut:] = (toks2[:, cut:] + 7) % 50000
    alt = layer.forward(x2, toks2)
    causal_err = float(np.max(np.abs(base[:, :cut] - alt[:, :cut])))
    params = layer.parameter_count()
    actual = sum(int(a.size) for a in (layer.shard_tables, layer.w_q, layer.w_k, layer.w_v, layer.q_norm_weight,
                                       layer.k_norm_weight, layer.conv_weight, layer.conv_bias, layer.w_out)) + 1
    return {"command": "verify-h10", "causal_max_abs_error": causal_err, "causal_ok": causal_err <= 1e-12,
            "parameter_count": params, "parameter_count_matches_arrays": actual == params["total"],
            "flop_count_b1_t4096": layer.flop_count(1, 4096),
            "hash_multipliers": list(layer.hash_multipliers)}


def _verify_h11(seed: int) -> dict[str, Any]:
    head = H11DflyConfidenceHead(seed=seed)
    rng = np.random.default_rng(seed)
    out = head.forward(rng.normal(size=(2, 8, head.d_model)))
    grid = np.repeat(np.arange(10) / 10.0 + 0.05, 100)
    acc = np.concatenate([(np.arange(100) < round(100 * c)) for c in np.arange(10) / 10.0 + 0.05])
    report = head.verify_acceptance_and_calibration(grid, acc)
    c = out.confidence_scores
    return {"command": "verify-h11", "confidence_in_open_unit_interval": bool(c.min() > 0.0 and c.max() < 1.0),
            "draft_logits_shape": list(out.draft_logits.shape), "calibration": report.to_dict(),
            "parameter_count": head.parameter_count(), "flop_count_b1_t4096": head.flop_count(1, 4096)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wave35_cleanroom_moi_architectures",
                                     description="Wave 35 clean-room MoI architecture references")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("blueprints", help="print exact blueprint formulas")
    p.add_argument("--name", default=None)
    p.add_argument("--output", default=None)
    p = sub.add_parser("verify-h10", help="verify the PLE N-gram layer")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p = sub.add_parser("verify-h11", help="verify the dfly confidence head")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p = sub.add_parser("verify-byoe", help="verify BYOE composition")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--non-orthogonal", action="store_true", help="use colliding router keys (expected to fail)")
    p.add_argument("--output", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "blueprints":
            data = ({args.name: get_cleanroom_blueprint(args.name).summary()} if args.name
                    else build_blueprint_catalog())
            _emit({"command": "blueprints", "blueprints": data}, args.output)
            return 0
        if args.command == "verify-h10":
            payload = _verify_h10(args.seed)
            _emit(payload, args.output)
            return 0 if payload["causal_ok"] and payload["parameter_count_matches_arrays"] else 1
        if args.command == "verify-h11":
            payload = _verify_h11(args.seed)
            _emit(payload, args.output)
            return 0 if payload["confidence_in_open_unit_interval"] and payload["calibration"]["calibration_passed"] else 1
        composer, probes = build_reference_byoe_suite(args.seed, orthogonal=not args.non_orthogonal)
        result = composer.compose_and_validate(probes)
        _emit({"command": "verify-byoe", "orthogonal": not args.non_orthogonal, "result": result.to_dict()}, args.output)
        return 0 if result.passed else 1
    except (SafetyViolationError, KeyError, ValueError) as exc:
        print(json.dumps({"generated_at_et": now_et_str(), "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
