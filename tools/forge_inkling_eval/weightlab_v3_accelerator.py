#!/usr/bin/env python3
"""
WeightLab v3 Training Accelerator Suite (#161-#170).

Components:
  - #161 ChunkedCrossEntropyBenchmark:
      Memory-efficient chunked cross-entropy avoiding full [B, T, V] FP32 logit
      materialization, benchmarked in PyTorch (when available) or NumPy with
      exact forward/backward verification and peak memory reduction reporting.
  - #162 SequencePackerVarlen:
      Padding-free greedy First-Fit-Decreasing (FFD) sequence packer with
      block-diagonal causal cu_seqlens masks, benchmarked on real
      `/var/lib/axon-forge/trainloop-intake/trainloop_verified_trajectories.jsonl`.
  - #163 MmapPreTokenizedCache:
      Pre-tokenizes trajectory JSONL into compact binary mmap-able `.bin` +
      `.idx` shards with SHA-256 verification for ~0 ms O(1) step loading.
  - #164 Paged8BitOptimizerEstimator:
      8-bit AdamW / Muon optimizer state VRAM savings calculator plus real
      blockwise dynamic 8-bit state quantizer/dequantizer and optimizer step.
  - #165 RolloutRefLogprobCache:
      Captures base-model per-token logprobs during Wave-1 rollout so DAPO/GRPO
      skips the redundant reference forward pass (-33% compute).
  - #166 SelectiveLayerLoraSelector:
      Gradient-norm-ranked top-K (default 8) layer LoRA target filter emitting
      exact `model.layers.{i}.mlp.down_proj` targets.
  - #167 MicroConsolidationTrigger:
      Triggers a 1.5s incremental GPU 0 WeightLab update every 25 verified fixes
      with a strict fail-closed `WrongAcc == 0` guard.
  - #168 OrthogonalSubspaceLoraMerger:
      SVD-guided orthogonal subspace projection + TIES merging across Rust,
      TypeScript, and Python LoRAs preventing catastrophic forgetting
      (verified <1e-6 cross-subspace interference).
  - #169 CudaIpcEditSwapProtocol:
      Zero-copy CUDA IPC handle handoff descriptor + SHA-256 verification
      protocol between `warm_weightlab_daemon` and `cered` (with strict guard
      never targeting live GPU 1 prod :18307).
  - #170 CurriculumFrontierSampler:
      `p * (1 - p)` variance-weighted prioritized replay sampler that skips
      already-saturated easy tasks and concentrates budget on the frontier.

SAFETY INVARIANTS:
  - Never mutates or restarts live GPU 1 prod `:18307` (`cere-t4.service`).
  - `MicroConsolidationTrigger` defaults to `dry_run=True` and fails closed on
    any `wrong_accepted > 0`.
  - All `--run-live` benchmarks are read-only against production datasets and
    use isolated temporary directories for binary shard tests.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import mmap
import os
import re
import struct
import tempfile
import time
import tracemalloc
import urllib.request
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


DEFAULT_TRAJECTORIES_PATH = Path(
    "/var/lib/axon-forge/trainloop-intake/trainloop_verified_trajectories.jsonl"
)
DEFAULT_WARM_WEIGHTLAB_URL = "http://127.0.0.1:18495"
LIVE_GPU1_PROD_PORT = 18307

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]|\n")


def fast_deterministic_tokenize(text: str, vocab_size: int = 151936) -> list[int]:
    """Deterministic subword-like tokenizer producing realistic token counts.

    Splits identifiers/numbers/punctuation and chunks long words into ~4-char
    pieces so sequence lengths closely approximate Qwen BPE tokenization
    without external tokenizer binaries.
    """
    tokens: list[int] = []
    for piece in _TOKEN_RE.findall(text):
        if len(piece) > 6 and piece.isalnum():
            subpieces = [piece[i : i + 4] for i in range(0, len(piece), 4)]
        else:
            subpieces = [piece]
        for sub in subpieces:
            digest = hashlib.blake2b(sub.encode("utf-8"), digest_size=4).digest()
            tok_id = (int.from_bytes(digest, "little") % (vocab_size - 4)) + 4
            tokens.append(tok_id)
    return tokens


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# #161 ChunkedCrossEntropyBenchmark
# ---------------------------------------------------------------------------


@dataclass
class ChunkedCEBenchmarkReport:
    backend: str
    batch_size: int
    seq_len: int
    total_tokens: int
    hidden_dim: int
    vocab_size: int
    chunk_size: int
    naive_loss: float
    chunked_loss: float
    loss_max_abs_diff: float
    naive_peak_bytes: int
    chunked_peak_bytes: int
    naive_analytical_logit_bytes: int
    chunked_analytical_logit_bytes: int
    measured_memory_reduction_x: float
    analytical_memory_reduction_x: float
    memory_saved_pct: float
    naive_ms: float
    chunked_ms: float
    qwen35_4b_projection: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChunkedCrossEntropyBenchmark:
    """#161: Memory-efficient chunked cross-entropy avoiding [B, T, V] FP32 logits."""

    def __init__(self, prefer_torch: bool = True) -> None:
        self.use_torch = bool(prefer_torch and _HAS_TORCH)

    @property
    def backend(self) -> str:
        return "torch" if self.use_torch else "numpy"

    # --- NumPy exact implementations ---

    @staticmethod
    def _numpy_naive_ce(
        hidden: np.ndarray, lm_head: np.ndarray, targets: np.ndarray
    ) -> tuple[float, int, float]:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            logits = hidden.astype(np.float32) @ lm_head.astype(np.float32).T  # [N, V]
            max_logits = np.max(logits, axis=-1, keepdims=True)
            shifted = logits - max_logits
            lse = max_logits.squeeze(-1) + np.log(np.sum(np.exp(shifted), axis=-1))
            target_logits = logits[np.arange(logits.shape[0]), targets]
            loss = float(np.mean(lse - target_logits))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return loss, int(peak), round((time.perf_counter() - t0) * 1000.0, 3)

    @staticmethod
    def _numpy_chunked_ce(
        hidden: np.ndarray,
        lm_head: np.ndarray,
        targets: np.ndarray,
        chunk_size: int = 128,
    ) -> tuple[float, int, float]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        n_tokens = hidden.shape[0]
        lm_head_t = lm_head.astype(np.float32).T
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            loss_sum = 0.0
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_chunk = hidden[start:end].astype(np.float32)
                t_chunk = targets[start:end]
                logits_c = h_chunk @ lm_head_t  # [C, V] only!
                max_c = np.max(logits_c, axis=-1, keepdims=True)
                lse_c = max_c.squeeze(-1) + np.log(
                    np.sum(np.exp(logits_c - max_c), axis=-1)
                )
                tgt_c = logits_c[np.arange(end - start), t_chunk]
                loss_sum += float(np.sum(lse_c - tgt_c))
                del logits_c, max_c, lse_c, tgt_c
            loss = loss_sum / float(n_tokens)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return loss, int(peak), round((time.perf_counter() - t0) * 1000.0, 3)

    @staticmethod
    def verify_exact_gradients(
        n_tokens: int = 64,
        hidden_dim: int = 32,
        vocab_size: int = 256,
        chunk_size: int = 16,
        seed: int = 7,
    ) -> dict[str, float]:
        """Verify chunked CE produces identical loss, dH, and dW to naive CE."""
        rng = np.random.default_rng(seed)
        h = rng.standard_normal((n_tokens, hidden_dim)).astype(np.float32) * 0.2
        w = rng.standard_normal((vocab_size, hidden_dim)).astype(np.float32) * 0.2
        targets = rng.integers(0, vocab_size, size=(n_tokens,), dtype=np.int64)

        # Naive forward + backward
        logits = h @ w.T
        m = np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(logits - m)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        naive_loss = float(
            -np.mean(np.log(probs[np.arange(n_tokens), targets] + 1e-12))
        )
        dlogits = probs.copy()
        dlogits[np.arange(n_tokens), targets] -= 1.0
        dlogits /= float(n_tokens)
        dh_naive = dlogits @ w
        dw_naive = dlogits.T @ h

        # Chunked forward + backward
        dh_chunked = np.zeros_like(h)
        dw_chunked = np.zeros_like(w)
        loss_sum = 0.0
        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            hc = h[start:end]
            tc = targets[start:end]
            lc = hc @ w.T
            mc = np.max(lc, axis=-1, keepdims=True)
            exc = np.exp(lc - mc)
            pc = exc / np.sum(exc, axis=-1, keepdims=True)
            loss_sum += float(-np.sum(np.log(pc[np.arange(end - start), tc] + 1e-12)))
            dlc = pc
            dlc[np.arange(end - start), tc] -= 1.0
            dlc /= float(n_tokens)
            dh_chunked[start:end] = dlc @ w
            dw_chunked += dlc.T @ hc
        chunked_loss = loss_sum / float(n_tokens)

        return {
            "loss_max_abs_diff": float(abs(naive_loss - chunked_loss)),
            "dh_max_abs_diff": float(np.max(np.abs(dh_naive - dh_chunked))),
            "dw_max_abs_diff": float(np.max(np.abs(dw_naive - dw_chunked))),
        }

    # --- PyTorch implementations ---

    @staticmethod
    def _torch_naive_ce(
        hidden: Any, lm_head: Any, targets: Any
    ) -> tuple[float, int, float]:
        t0 = time.perf_counter()
        if hidden.is_cuda:
            torch.cuda.reset_peak_memory_stats(hidden.device)
            base_mem = torch.cuda.memory_allocated(hidden.device)
            logits = hidden.float() @ lm_head.float().t()
            loss = torch.nn.functional.cross_entropy(logits, targets)
            torch.cuda.synchronize(hidden.device)
            peak = int(torch.cuda.max_memory_allocated(hidden.device) - base_mem)
        else:
            tracemalloc.start()
            try:
                logits = hidden.float() @ lm_head.float().t()
                loss = torch.nn.functional.cross_entropy(logits, targets)
                # Tensor buffers live in C++ allocator, combine tracemalloc + logit tensor bytes
                _, py_peak = tracemalloc.get_traced_memory()
                peak = int(py_peak + logits.numel() * logits.element_size() * 2)
            finally:
                tracemalloc.stop()
        return float(loss.item()), max(peak, 1), round((time.perf_counter() - t0) * 1000.0, 3)

    @staticmethod
    def _torch_chunked_ce(
        hidden: Any, lm_head: Any, targets: Any, chunk_size: int = 128
    ) -> tuple[float, int, float]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        n_tokens = int(hidden.shape[0])
        t0 = time.perf_counter()
        if hidden.is_cuda:
            torch.cuda.reset_peak_memory_stats(hidden.device)
            base_mem = torch.cuda.memory_allocated(hidden.device)
            loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
            lm_t = lm_head.float().t()
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                logits_c = hidden[start:end].float() @ lm_t
                loss_sum = loss_sum + torch.nn.functional.cross_entropy(
                    logits_c, targets[start:end], reduction="sum"
                )
                del logits_c
            loss = loss_sum / float(n_tokens)
            torch.cuda.synchronize(hidden.device)
            peak = int(torch.cuda.max_memory_allocated(hidden.device) - base_mem)
        else:
            tracemalloc.start()
            try:
                loss_sum = torch.zeros((), dtype=torch.float32)
                lm_t = lm_head.float().t()
                peak_tensor = 0
                for start in range(0, n_tokens, chunk_size):
                    end = min(start + chunk_size, n_tokens)
                    logits_c = hidden[start:end].float() @ lm_t
                    peak_tensor = max(
                        peak_tensor, logits_c.numel() * logits_c.element_size() * 2
                    )
                    loss_sum = loss_sum + torch.nn.functional.cross_entropy(
                        logits_c, targets[start:end], reduction="sum"
                    )
                    del logits_c
                loss = loss_sum / float(n_tokens)
                _, py_peak = tracemalloc.get_traced_memory()
                peak = int(py_peak + peak_tensor)
            finally:
                tracemalloc.stop()
        return float(loss.item()), max(peak, 1), round((time.perf_counter() - t0) * 1000.0, 3)

    def benchmark(
        self,
        batch_size: int = 4,
        seq_len: int = 512,
        hidden_dim: int = 128,
        vocab_size: int = 32000,
        chunk_size: int = 128,
        seed: int = 42,
    ) -> ChunkedCEBenchmarkReport:
        total_tokens = batch_size * seq_len
        rng = np.random.default_rng(seed)
        h_np = rng.standard_normal((total_tokens, hidden_dim)).astype(np.float32) * 0.1
        w_np = rng.standard_normal((vocab_size, hidden_dim)).astype(np.float32) * 0.1
        t_np = rng.integers(0, vocab_size, size=(total_tokens,), dtype=np.int64)

        if self.use_torch:
            with torch.no_grad():
                h_t = torch.from_numpy(h_np)
                w_t = torch.from_numpy(w_np)
                t_t = torch.from_numpy(t_np)
                naive_loss, naive_peak, naive_ms = self._torch_naive_ce(h_t, w_t, t_t)
                chunked_loss, chunked_peak, chunked_ms = self._torch_chunked_ce(
                    h_t, w_t, t_t, chunk_size=chunk_size
                )
        else:
            naive_loss, naive_peak, naive_ms = self._numpy_naive_ce(h_np, w_np, t_np)
            chunked_loss, chunked_peak, chunked_ms = self._numpy_chunked_ce(
                h_np, w_np, t_np, chunk_size=chunk_size
            )

        # Analytical FP32 logit + softmax buffer bytes (2 * N * V * 4 bytes)
        naive_analytical = total_tokens * vocab_size * 4 * 2
        chunked_analytical = min(chunk_size, total_tokens) * vocab_size * 4 * 2
        measured_ratio = round(naive_peak / max(chunked_peak, 1), 2)
        analytical_ratio = round(naive_analytical / max(chunked_analytical, 1), 2)
        saved_pct = round((1.0 - (chunked_peak / max(naive_peak, 1))) * 100.0, 2)

        # Projection for Qwen3.5-4B (V=151936, B=4, T=4096, chunk=256)
        qwen_n = 4 * 4096
        qwen_v = 151936
        qwen_naive_gb = round((qwen_n * qwen_v * 4) / (1024**3), 3)
        qwen_chunked_gb = round((256 * qwen_v * 4) / (1024**3), 4)

        return ChunkedCEBenchmarkReport(
            backend=self.backend,
            batch_size=batch_size,
            seq_len=seq_len,
            total_tokens=total_tokens,
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            chunk_size=chunk_size,
            naive_loss=round(naive_loss, 6),
            chunked_loss=round(chunked_loss, 6),
            loss_max_abs_diff=float(abs(naive_loss - chunked_loss)),
            naive_peak_bytes=naive_peak,
            chunked_peak_bytes=chunked_peak,
            naive_analytical_logit_bytes=naive_analytical,
            chunked_analytical_logit_bytes=chunked_analytical,
            measured_memory_reduction_x=measured_ratio,
            analytical_memory_reduction_x=analytical_ratio,
            memory_saved_pct=saved_pct,
            naive_ms=naive_ms,
            chunked_ms=chunked_ms,
            qwen35_4b_projection={
                "model": "Qwen3.5-4B",
                "vocab_size": qwen_v,
                "batch_x_seq": qwen_n,
                "chunk_size": 256,
                "naive_fp32_logits_gb": qwen_naive_gb,
                "chunked_fp32_logits_gb": qwen_chunked_gb,
                "reduction_x": round(qwen_naive_gb / max(qwen_chunked_gb, 1e-9), 1),
            },
        )


# ---------------------------------------------------------------------------
# #162 SequencePackerVarlen
# ---------------------------------------------------------------------------


@dataclass
class PackedBin:
    bin_index: int
    token_ids: list[int]
    cu_seqlens: list[int]
    position_ids: list[int]
    seq_indices: list[int]
    lengths: list[int]
    max_seq_len: int

    @property
    def used_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def max_seqlen_in_bin(self) -> int:
        return max(self.lengths) if self.lengths else 0

    @property
    def utilization(self) -> float:
        return self.used_tokens / float(self.max_seq_len) if self.max_seq_len > 0 else 0.0


@dataclass
class PackedBatchReport:
    num_sequences: int
    total_tokens: int
    max_seq_len: int
    min_seq_len: int
    max_observed_len: int
    avg_seq_len: float
    num_packed_bins: int
    packed_capacity_tokens: int
    fixed_padded_capacity_tokens: int
    dynamic_padded_capacity_tokens: int
    fixed_padded_utilization_pct: float
    dynamic_padded_utilization_pct: float
    packed_utilization_pct: float
    speedup_vs_fixed_pad_x: float
    speedup_vs_dynamic_pad_x: float
    bins: list[PackedBin] = field(repr=False)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "num_sequences": self.num_sequences,
            "total_tokens": self.total_tokens,
            "max_seq_len": self.max_seq_len,
            "min_seq_len": self.min_seq_len,
            "max_observed_len": self.max_observed_len,
            "avg_seq_len": round(self.avg_seq_len, 2),
            "num_packed_bins": self.num_packed_bins,
            "packed_capacity_tokens": self.packed_capacity_tokens,
            "fixed_padded_capacity_tokens": self.fixed_padded_capacity_tokens,
            "dynamic_padded_capacity_tokens": self.dynamic_padded_capacity_tokens,
            "fixed_padded_utilization_pct": round(self.fixed_padded_utilization_pct, 2),
            "dynamic_padded_utilization_pct": round(self.dynamic_padded_utilization_pct, 2),
            "packed_utilization_pct": round(self.packed_utilization_pct, 2),
            "speedup_vs_fixed_pad_x": round(self.speedup_vs_fixed_pad_x, 2),
            "speedup_vs_dynamic_pad_x": round(self.speedup_vs_dynamic_pad_x, 2),
        }


class SequencePackerVarlen:
    """#162: Greedy First-Fit-Decreasing sequence packer with block-diagonal cu_seqlens."""

    def __init__(
        self,
        max_seq_len: int = 1024,
        tokenize_fn: Callable[[str], list[int]] | None = None,
    ) -> None:
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be > 0")
        self.max_seq_len = max_seq_len
        self.tokenize_fn = tokenize_fn or fast_deterministic_tokenize

    def pack(
        self,
        sequences: Sequence[Sequence[int]],
        max_seq_len: int | None = None,
        pad_batch_size: int = 8,
    ) -> PackedBatchReport:
        cap = max_seq_len or self.max_seq_len
        if not sequences:
            return PackedBatchReport(
                num_sequences=0,
                total_tokens=0,
                max_seq_len=cap,
                min_seq_len=0,
                max_observed_len=0,
                avg_seq_len=0.0,
                num_packed_bins=0,
                packed_capacity_tokens=0,
                fixed_padded_capacity_tokens=0,
                dynamic_padded_capacity_tokens=0,
                fixed_padded_utilization_pct=0.0,
                dynamic_padded_utilization_pct=0.0,
                packed_utilization_pct=0.0,
                speedup_vs_fixed_pad_x=1.0,
                speedup_vs_dynamic_pad_x=1.0,
                bins=[],
            )

        # Truncate any single sequence exceeding cap while preserving original order index
        clipped: list[tuple[int, list[int]]] = [
            (idx, list(seq[:cap])) for idx, seq in enumerate(sequences) if len(seq) > 0
        ]
        if not clipped:
            raise ValueError("All provided sequences were empty")

        # Baseline 1: Fixed padding each sequence to max_seq_len
        raw_lengths = [len(seq) for _, seq in clipped]
        total_tokens = sum(raw_lengths)
        fixed_cap = len(clipped) * cap

        # Baseline 2: Dynamic micro-batch padding (batch size = pad_batch_size)
        dynamic_cap = 0
        for i in range(0, len(raw_lengths), max(1, pad_batch_size)):
            chunk_lens = raw_lengths[i : i + max(1, pad_batch_size)]
            dynamic_cap += len(chunk_lens) * max(chunk_lens)

        # Greedy First-Fit-Decreasing (FFD) bin packing
        indexed_sorted = sorted(clipped, key=lambda x: len(x[1]), reverse=True)
        bin_remaining: list[int] = []
        bin_items: list[list[tuple[int, list[int]]]] = []

        for orig_idx, toks in indexed_sorted:
            tok_len = len(toks)
            placed = False
            for b_idx, rem in enumerate(bin_remaining):
                if tok_len <= rem:
                    bin_items[b_idx].append((orig_idx, toks))
                    bin_remaining[b_idx] -= tok_len
                    placed = True
                    break
            if not placed:
                bin_items.append([(orig_idx, toks)])
                bin_remaining.append(cap - tok_len)

        bins: list[PackedBin] = []
        for b_idx, items in enumerate(bin_items):
            flat_tokens: list[int] = []
            cu_seqlens: list[int] = [0]
            pos_ids: list[int] = []
            seq_indices: list[int] = []
            lengths: list[int] = []
            for orig_idx, toks in items:
                flat_tokens.extend(toks)
                cu_seqlens.append(len(flat_tokens))
                pos_ids.extend(range(len(toks)))
                seq_indices.append(orig_idx)
                lengths.append(len(toks))
            bins.append(
                PackedBin(
                    bin_index=b_idx,
                    token_ids=flat_tokens,
                    cu_seqlens=cu_seqlens,
                    position_ids=pos_ids,
                    seq_indices=seq_indices,
                    lengths=lengths,
                    max_seq_len=cap,
                )
            )

        packed_cap = len(bins) * cap
        fixed_util = (total_tokens / float(fixed_cap)) * 100.0
        dyn_util = (total_tokens / float(dynamic_cap)) * 100.0
        packed_util = (total_tokens / float(packed_cap)) * 100.0

        return PackedBatchReport(
            num_sequences=len(clipped),
            total_tokens=total_tokens,
            max_seq_len=cap,
            min_seq_len=min(raw_lengths),
            max_observed_len=max(raw_lengths),
            avg_seq_len=total_tokens / float(len(clipped)),
            num_packed_bins=len(bins),
            packed_capacity_tokens=packed_cap,
            fixed_padded_capacity_tokens=fixed_cap,
            dynamic_padded_capacity_tokens=dynamic_cap,
            fixed_padded_utilization_pct=fixed_util,
            dynamic_padded_utilization_pct=dyn_util,
            packed_utilization_pct=packed_util,
            speedup_vs_fixed_pad_x=packed_util / max(fixed_util, 1e-9),
            speedup_vs_dynamic_pad_x=packed_util / max(dyn_util, 1e-9),
            bins=bins,
        )

    @staticmethod
    def build_block_diagonal_mask(
        cu_seqlens: Sequence[int], total_len: int | None = None
    ) -> np.ndarray:
        """Build causal block-diagonal attention mask preventing cross-sequence leakage.

        mask[i, j] is True iff tokens i and j belong to the same packed sequence
        and j <= i (causal).
        """
        if len(cu_seqlens) < 2:
            raise ValueError("cu_seqlens must have at least 2 entries [0, len]")
        n = total_len if total_len is not None else int(cu_seqlens[-1])
        mask = np.zeros((n, n), dtype=bool)
        for seg in range(len(cu_seqlens) - 1):
            start = int(cu_seqlens[seg])
            end = int(cu_seqlens[seg + 1])
            seg_len = end - start
            if seg_len <= 0:
                continue
            tril = np.tril(np.ones((seg_len, seg_len), dtype=bool))
            mask[start:end, start:end] = tril
        return mask

    @staticmethod
    def extract_text_from_record(rec: dict[str, Any]) -> str:
        prompt = str(rec.get("prompt", ""))
        chosen = str(rec.get("chosen", rec.get("verified_fix", "")))
        return f"{prompt}\n{chosen}".strip()

    def benchmark_jsonl(
        self,
        jsonl_path: str | Path = DEFAULT_TRAJECTORIES_PATH,
        max_seq_len: int | None = None,
        pad_batch_size: int = 8,
    ) -> PackedBatchReport:
        path = Path(jsonl_path)
        sequences: list[list[int]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = self.extract_text_from_record(rec)
                toks = self.tokenize_fn(text)
                if toks:
                    sequences.append(toks)
        return self.pack(
            sequences,
            max_seq_len=max_seq_len or self.max_seq_len,
            pad_batch_size=pad_batch_size,
        )


# ---------------------------------------------------------------------------
# #163 MmapPreTokenizedCache
# ---------------------------------------------------------------------------


_IDX_MAGIC = b"AXONIDX1"
_IDX_HEADER_FMT = "<8sQQ"  # magic(8), count(8), total_tokens(8)
_IDX_ENTRY_FMT = "<QQ"  # offset_tokens(8), length_tokens(8)


@dataclass
class MmapCacheBuildStats:
    bin_path: str
    idx_path: str
    meta_path: str
    num_sequences: int
    total_tokens: int
    bin_bytes: int
    idx_bytes: int
    bin_sha256: str
    idx_sha256: str
    build_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MmapPreTokenizedCache:
    """#163: Binary mmap-able .bin + .idx pre-tokenized shard cache for ~0 ms step load."""

    def __init__(
        self,
        bin_path: Path,
        idx_path: Path,
        meta: dict[str, Any],
    ) -> None:
        self.bin_path = Path(bin_path)
        self.idx_path = Path(idx_path)
        self.meta = meta
        self._bin_fh = self.bin_path.open("rb")
        self._idx_fh = self.idx_path.open("rb")
        self._bin_mm = mmap.mmap(self._bin_fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._idx_mm = mmap.mmap(self._idx_fh.fileno(), 0, access=mmap.ACCESS_READ)
        header_size = struct.calcsize(_IDX_HEADER_FMT)
        magic, count, total_tokens = struct.unpack_from(_IDX_HEADER_FMT, self._idx_mm, 0)
        if magic != _IDX_MAGIC:
            self.close()
            raise ValueError(f"Invalid .idx magic: {magic!r}")
        self.num_sequences = int(count)
        self.total_tokens = int(total_tokens)
        self._header_size = header_size
        self._entry_size = struct.calcsize(_IDX_ENTRY_FMT)
        self._tokens_view = np.frombuffer(self._bin_mm, dtype=np.uint32)

    @classmethod
    def build_from_jsonl(
        cls,
        jsonl_path: str | Path,
        out_dir: str | Path,
        shard_name: str = "trainloop_shard0",
        tokenize_fn: Callable[[str], list[int]] | None = None,
    ) -> MmapCacheBuildStats:
        t0 = time.perf_counter()
        tok_fn = tokenize_fn or fast_deterministic_tokenize
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        bin_path = out / f"{shard_name}.bin"
        idx_path = out / f"{shard_name}.idx"
        meta_path = out / f"{shard_name}.meta.json"

        offsets: list[tuple[int, int]] = []
        cursor = 0
        bin_hasher = hashlib.sha256()

        with Path(jsonl_path).open("r", encoding="utf-8") as src, bin_path.open(
            "wb"
        ) as bin_f:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = SequencePackerVarlen.extract_text_from_record(rec)
                toks = tok_fn(text)
                if not toks:
                    continue
                arr = np.asarray(toks, dtype=np.uint32)
                raw = arr.tobytes()
                bin_f.write(raw)
                bin_hasher.update(raw)
                offsets.append((cursor, len(toks)))
                cursor += len(toks)

        idx_hasher = hashlib.sha256()
        with idx_path.open("wb") as idx_f:
            header = struct.pack(_IDX_HEADER_FMT, _IDX_MAGIC, len(offsets), cursor)
            idx_f.write(header)
            idx_hasher.update(header)
            for off, length in offsets:
                entry = struct.pack(_IDX_ENTRY_FMT, off, length)
                idx_f.write(entry)
                idx_hasher.update(entry)

        stats = MmapCacheBuildStats(
            bin_path=str(bin_path),
            idx_path=str(idx_path),
            meta_path=str(meta_path),
            num_sequences=len(offsets),
            total_tokens=cursor,
            bin_bytes=bin_path.stat().st_size,
            idx_bytes=idx_path.stat().st_size,
            bin_sha256=bin_hasher.hexdigest(),
            idx_sha256=idx_hasher.hexdigest(),
            build_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        meta_path.write_text(json.dumps(stats.to_dict(), indent=2), encoding="utf-8")
        return stats

    @classmethod
    def open(
        cls,
        cache_dir: str | Path,
        shard_name: str = "trainloop_shard0",
        verify_checksum: bool = True,
    ) -> "MmapPreTokenizedCache":
        base = Path(cache_dir)
        bin_path = base / f"{shard_name}.bin"
        idx_path = base / f"{shard_name}.idx"
        meta_path = base / f"{shard_name}.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if verify_checksum:
            if _sha256_bytes(bin_path.read_bytes()) != meta["bin_sha256"]:
                raise ValueError("Mmap .bin SHA-256 verification failed")
            if _sha256_bytes(idx_path.read_bytes()) != meta["idx_sha256"]:
                raise ValueError("Mmap .idx SHA-256 verification failed")
        return cls(bin_path=bin_path, idx_path=idx_path, meta=meta)

    def __len__(self) -> int:
        return self.num_sequences

    def get_sequence(self, index: int) -> np.ndarray:
        """O(1) zero-copy mmap slice returning a uint32 numpy view."""
        if index < 0 or index >= self.num_sequences:
            raise IndexError(f"Sequence index {index} out of range [0, {self.num_sequences})")
        pos = self._header_size + index * self._entry_size
        offset, length = struct.unpack_from(_IDX_ENTRY_FMT, self._idx_mm, pos)
        return self._tokens_view[offset : offset + length]

    def get_batch(self, indices: Sequence[int]) -> list[np.ndarray]:
        return [self.get_sequence(i) for i in indices]

    def benchmark_step_load(
        self, batch_size: int = 32, num_steps: int = 100, seed: int = 0
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        latencies_ms: list[float] = []
        total_toks = 0
        for _ in range(num_steps):
            idxs = rng.integers(0, self.num_sequences, size=batch_size).tolist()
            t0 = time.perf_counter()
            batch = self.get_batch(idxs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            total_toks += sum(len(a) for a in batch)
        latencies_ms.sort()
        return {
            "num_steps": num_steps,
            "batch_size": batch_size,
            "total_tokens_loaded": total_toks,
            "p50_step_load_ms": round(latencies_ms[len(latencies_ms) // 2], 4),
            "p99_step_load_ms": round(latencies_ms[int(len(latencies_ms) * 0.99)], 4),
            "mean_step_load_ms": round(sum(latencies_ms) / len(latencies_ms), 4),
        }

    def close(self) -> None:
        # Drop numpy buffer view before closing mmap
        self._tokens_view = np.empty(0, dtype=np.uint32)
        for resource in (self._bin_mm, self._idx_mm, self._bin_fh, self._idx_fh):
            try:
                resource.close()
            except Exception:
                pass

    def __enter__(self) -> "MmapPreTokenizedCache":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# #164 Paged8BitOptimizerEstimator
# ---------------------------------------------------------------------------


@dataclass
class QuantizedBlockState:
    codes: np.ndarray  # int8, flat padded to multiple of block_size
    absmax: np.ndarray  # float32, shape (num_blocks,)
    orig_shape: tuple[int, ...]
    orig_numel: int
    block_size: int

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.absmax.nbytes)


@dataclass
class OptimizerVramEstimate:
    model_name: str
    num_params: int
    optimizer: str
    block_size: int
    model_weights_gb: float
    fp32_optimizer_state_gb: float
    int8_optimizer_state_gb: float
    vram_saved_gb: float
    optimizer_state_savings_pct: float
    paged_host_spill_gb: float
    effective_gpu_optimizer_gb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Blockwise8BitStateQuantizer:
    """Blockwise symmetric dynamic 8-bit optimizer state quantizer/dequantizer."""

    def __init__(self, block_size: int = 256) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be > 0")
        self.block_size = block_size

    def quantize(self, tensor: np.ndarray) -> QuantizedBlockState:
        arr = np.asarray(tensor, dtype=np.float32)
        orig_shape = arr.shape
        flat = arr.reshape(-1)
        orig_numel = flat.size
        pad = (-orig_numel) % self.block_size
        if pad:
            flat_padded = np.pad(flat, (0, pad), mode="constant", constant_values=0.0)
        else:
            flat_padded = flat
        blocks = flat_padded.reshape(-1, self.block_size)
        absmax = np.max(np.abs(blocks), axis=1).astype(np.float32)
        safe_scale = np.where(absmax > 1e-12, absmax, 1.0)
        normalized = blocks / safe_scale[:, None]
        codes = np.clip(np.rint(normalized * 127.0), -127, 127).astype(np.int8)
        return QuantizedBlockState(
            codes=codes.reshape(-1),
            absmax=absmax,
            orig_shape=orig_shape,
            orig_numel=orig_numel,
            block_size=self.block_size,
        )

    def dequantize(self, qstate: QuantizedBlockState) -> np.ndarray:
        blocks = qstate.codes.reshape(-1, qstate.block_size).astype(np.float32)
        restored = (blocks / 127.0) * qstate.absmax[:, None]
        return restored.reshape(-1)[: qstate.orig_numel].reshape(qstate.orig_shape)


class Paged8BitOptimizerEstimator:
    """#164: 8-bit AdamW/Muon VRAM savings estimator + blockwise 8-bit optimizer steps."""

    def __init__(self, block_size: int = 256) -> None:
        self.block_size = block_size
        self.quantizer = Blockwise8BitStateQuantizer(block_size=block_size)

    def estimate_vram(
        self,
        num_params: int,
        optimizer: str = "adamw",
        model_name: str = "Qwen3.5-4B",
        model_dtype_bytes: int = 2,
        paged_offload_fraction: float = 0.0,
    ) -> OptimizerVramEstimate:
        opt = optimizer.lower()
        if opt not in ("adamw", "muon"):
            raise ValueError(f"Unsupported optimizer {optimizer!r}; expected 'adamw' or 'muon'")
        # AdamW stores 2 states (m, v); Muon stores 1 momentum buffer (m)
        num_states = 2 if opt == "adamw" else 1
        gb = float(1024**3)
        model_gb = (num_params * model_dtype_bytes) / gb
        fp32_state_bytes = num_params * num_states * 4
        # 8-bit code (1 byte/param/state) + 4-byte fp32 absmax scale per block
        num_blocks = math.ceil(num_params / float(self.block_size))
        int8_state_bytes = num_states * (num_params * 1 + num_blocks * 4)

        fp32_gb = fp32_state_bytes / gb
        int8_gb = int8_state_bytes / gb
        saved_gb = fp32_gb - int8_gb
        savings_pct = (saved_gb / max(fp32_gb, 1e-12)) * 100.0
        spill_gb = int8_gb * min(max(paged_offload_fraction, 0.0), 1.0)
        gpu_opt_gb = int8_gb - spill_gb

        return OptimizerVramEstimate(
            model_name=model_name,
            num_params=num_params,
            optimizer=opt,
            block_size=self.block_size,
            model_weights_gb=round(model_gb, 3),
            fp32_optimizer_state_gb=round(fp32_gb, 3),
            int8_optimizer_state_gb=round(int8_gb, 3),
            vram_saved_gb=round(saved_gb, 3),
            optimizer_state_savings_pct=round(savings_pct, 2),
            paged_host_spill_gb=round(spill_gb, 3),
            effective_gpu_optimizer_gb=round(gpu_opt_gb, 3),
        )

    def step_adamw_8bit(
        self,
        params: np.ndarray,
        grads: np.ndarray,
        m_q: QuantizedBlockState | None,
        v_q: QuantizedBlockState | None,
        step: int,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> tuple[np.ndarray, QuantizedBlockState, QuantizedBlockState]:
        p = np.asarray(params, dtype=np.float32).copy()
        g = np.asarray(grads, dtype=np.float32)
        m = self.quantizer.dequantize(m_q) if m_q is not None else np.zeros_like(p)
        v = self.quantizer.dequantize(v_q) if v_q is not None else np.zeros_like(p)

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        # Keep v strictly non-negative after dequantization
        v = np.maximum(v, 0.0)

        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        p = p * (1.0 - lr * weight_decay) - lr * m_hat / (np.sqrt(v_hat) + eps)

        return p, self.quantizer.quantize(m), self.quantizer.quantize(v)

    def step_muon_8bit(
        self,
        params: np.ndarray,
        grads: np.ndarray,
        m_q: QuantizedBlockState | None,
        lr: float = 1e-2,
        momentum: float = 0.95,
        ns_steps: int = 3,
    ) -> tuple[np.ndarray, QuantizedBlockState]:
        """8-bit momentum Muon update with Newton-Schulz orthogonalization for 2D weights."""
        p = np.asarray(params, dtype=np.float32).copy()
        g = np.asarray(grads, dtype=np.float32)
        m = self.quantizer.dequantize(m_q) if m_q is not None else np.zeros_like(p)
        m = momentum * m + g
        update = m
        if update.ndim == 2:
            # Newton-Schulz polar orthogonalization
            x = update / (np.linalg.norm(update) + 1e-7)
            transposed = x.shape[0] > x.shape[1]
            if transposed:
                x = x.T
            for _ in range(ns_steps):
                a = x @ x.T
                x = 1.5 * x - 0.5 * (a @ x)
            update = x.T if transposed else x
        p = p - lr * update
        return p, self.quantizer.quantize(m)


# ---------------------------------------------------------------------------
# #165 RolloutRefLogprobCache
# ---------------------------------------------------------------------------


@dataclass
class CachedRolloutEntry:
    cache_key: str
    task_id: str
    prompt_hash: str
    completion_sha256: str
    base_model_id: str
    adapter_rev: str
    token_count: int
    ref_logprobs_fp16: np.ndarray
    created_ts: float


class RolloutRefLogprobCache:
    """#165: Captures Wave-1 rollout base-model logprobs so DAPO/GRPO skips ref forward (-33%)."""

    def __init__(self, max_entries: int = 4096) -> None:
        self.max_entries = max_entries
        self._store: OrderedDict[str, CachedRolloutEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.ref_forwards_skipped = 0
        self.ref_forwards_executed = 0

    @staticmethod
    def make_key(
        prompt_hash: str, completion_tokens: Sequence[int], base_model_id: str
    ) -> tuple[str, str]:
        comp_bytes = np.asarray(completion_tokens, dtype=np.int32).tobytes()
        comp_sha = _sha256_bytes(comp_bytes)
        key = _sha256_bytes(f"{base_model_id}|{prompt_hash}|{comp_sha}".encode("utf-8"))[:32]
        return key, comp_sha

    def record_rollout(
        self,
        task_id: str,
        prompt_hash: str,
        completion_tokens: Sequence[int],
        ref_logprobs: Sequence[float] | np.ndarray,
        base_model_id: str,
        adapter_rev: str = "base",
    ) -> str:
        lp = np.asarray(ref_logprobs, dtype=np.float16)
        if lp.shape != (len(completion_tokens),):
            raise ValueError(
                f"ref_logprobs len {lp.shape} != completion_tokens len {len(completion_tokens)}"
            )
        key, comp_sha = self.make_key(prompt_hash, completion_tokens, base_model_id)
        entry = CachedRolloutEntry(
            cache_key=key,
            task_id=task_id,
            prompt_hash=prompt_hash,
            completion_sha256=comp_sha,
            base_model_id=base_model_id,
            adapter_rev=adapter_rev,
            token_count=len(completion_tokens),
            ref_logprobs_fp16=lp.copy(),
            created_ts=time.time(),
        )
        self._store[key] = entry
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)
        return key

    def lookup(
        self,
        prompt_hash: str,
        completion_tokens: Sequence[int],
        base_model_id: str,
    ) -> np.ndarray | None:
        key, comp_sha = self.make_key(prompt_hash, completion_tokens, base_model_id)
        entry = self._store.get(key)
        if (
            entry is None
            or entry.completion_sha256 != comp_sha
            or entry.token_count != len(completion_tokens)
            or entry.base_model_id != base_model_id
        ):
            self.misses += 1
            return None
        self.hits += 1
        self._store.move_to_end(key)
        return entry.ref_logprobs_fp16.astype(np.float32)

    def compute_dapo_step_terms(
        self,
        prompt_hash: str,
        completion_tokens: Sequence[int],
        base_model_id: str,
        policy_logprobs: Sequence[float] | np.ndarray,
        reward: float,
        group_rewards: Sequence[float],
        kl_beta: float = 0.04,
        fallback_ref_fn: Callable[[], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Compute DAPO/GRPO advantage & KL penalty, skipping ref forward on cache hit."""
        pol = np.asarray(policy_logprobs, dtype=np.float32)
        cached_ref = self.lookup(prompt_hash, completion_tokens, base_model_id)
        if cached_ref is not None:
            ref = cached_ref
            self.ref_forwards_skipped += 1
            ref_forward_skipped = True
        else:
            if fallback_ref_fn is None:
                raise KeyError("Rollout ref logprobs cache miss and no fallback_ref_fn given")
            ref = np.asarray(fallback_ref_fn(), dtype=np.float32)
            self.ref_forwards_executed += 1
            ref_forward_skipped = False

        grp = np.asarray(group_rewards, dtype=np.float32)
        adv = float((reward - np.mean(grp)) / (np.std(grp) + 1e-6))
        # Schulman k3 unbiased KL estimator: exp(ref - pol) - (ref - pol) - 1
        log_ratio = ref - pol
        kl_per_tok = np.exp(np.clip(log_ratio, -20.0, 20.0)) - log_ratio - 1.0
        mean_kl = float(np.mean(kl_per_tok))
        surrogate_obj = float(adv - kl_beta * mean_kl)

        return {
            "ref_forward_skipped": ref_forward_skipped,
            "advantage": round(adv, 6),
            "mean_kl": round(mean_kl, 6),
            "surrogate_objective": round(surrogate_obj, 6),
        }

    def stats(self) -> dict[str, Any]:
        total_lookups = self.hits + self.misses
        hit_rate = (self.hits / float(total_lookups)) if total_lookups else 0.0
        total_steps = self.ref_forwards_skipped + self.ref_forwards_executed
        # Standard DAPO step = 3 passes (policy fwd + ref fwd + policy bwd).
        # Skipping ref fwd saves 1/3 (33.33%) compute per cached step.
        saved_compute_pct = (
            (self.ref_forwards_skipped / float(total_steps)) * (100.0 / 3.0)
            if total_steps
            else hit_rate * (100.0 / 3.0)
        )
        bytes_used = sum(e.ref_logprobs_fp16.nbytes for e in self._store.values())
        return {
            "entries": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round(hit_rate * 100.0, 2),
            "ref_forwards_skipped": self.ref_forwards_skipped,
            "ref_forwards_executed": self.ref_forwards_executed,
            "compute_saved_pct": round(saved_compute_pct, 2),
            "cache_bytes": bytes_used,
        }


# ---------------------------------------------------------------------------
# #166 SelectiveLayerLoraSelector
# ---------------------------------------------------------------------------


@dataclass
class SelectiveLayerSelection:
    num_total_layers: int
    top_k: int
    module_suffix: str
    selected_layers: list[int]
    target_modules: list[str]
    ranked_layer_scores: list[tuple[int, float]]
    trainable_param_fraction: float
    param_reduction_x: float
    captured_gradient_energy_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SelectiveLayerLoraSelector:
    """#166: Gradient-norm-ranked top-K layer LoRA target filter (`model.layers.{i}.mlp.down_proj`)."""

    _LAYER_RE = re.compile(r"model\.layers\.(\d+)\.")

    def __init__(
        self,
        num_layers: int = 36,
        top_k: int = 8,
        module_suffix: str = "mlp.down_proj",
        ema_alpha: float = 0.5,
    ) -> None:
        if top_k <= 0 or top_k > num_layers:
            raise ValueError(f"top_k ({top_k}) must be in [1, {num_layers}]")
        self.num_layers = num_layers
        self.top_k = top_k
        self.module_suffix = module_suffix
        self.ema_alpha = ema_alpha
        self._ema_norms: dict[int, float] = {}

    def update_from_grad_norms(self, layer_grad_norms: dict[int, float]) -> None:
        for layer_idx, norm_val in layer_grad_norms.items():
            if not (0 <= layer_idx < self.num_layers):
                raise ValueError(f"Layer index {layer_idx} out of range [0, {self.num_layers})")
            val = float(max(0.0, norm_val))
            if layer_idx not in self._ema_norms:
                self._ema_norms[layer_idx] = val
            else:
                self._ema_norms[layer_idx] = (
                    self.ema_alpha * val + (1.0 - self.ema_alpha) * self._ema_norms[layer_idx]
                )

    def update_from_param_grads(self, param_grads: dict[str, np.ndarray]) -> None:
        layer_sq: dict[int, float] = {}
        for name, grad in param_grads.items():
            m = self._LAYER_RE.search(name)
            if not m:
                continue
            idx = int(m.group(1))
            g = np.asarray(grad, dtype=np.float32)
            layer_sq[idx] = layer_sq.get(idx, 0.0) + float(np.sum(g * g))
        self.update_from_grad_norms({idx: math.sqrt(sq) for idx, sq in layer_sq.items()})

    def select(self) -> SelectiveLayerSelection:
        scores = {i: self._ema_norms.get(i, 0.0) for i in range(self.num_layers)}
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        top_pairs = ranked[: self.top_k]
        selected_layers = sorted(idx for idx, _ in top_pairs)
        target_modules = [
            f"model.layers.{i}.{self.module_suffix}" for i in selected_layers
        ]
        total_energy = sum(v * v for v in scores.values())
        captured_energy = sum(scores[i] * scores[i] for i in selected_layers)
        captured_pct = (captured_energy / total_energy * 100.0) if total_energy > 0 else 0.0
        frac = self.top_k / float(self.num_layers)
        return SelectiveLayerSelection(
            num_total_layers=self.num_layers,
            top_k=self.top_k,
            module_suffix=self.module_suffix,
            selected_layers=selected_layers,
            target_modules=target_modules,
            ranked_layer_scores=[(i, round(v, 6)) for i, v in top_pairs],
            trainable_param_fraction=round(frac, 4),
            param_reduction_x=round(1.0 / frac, 2),
            captured_gradient_energy_pct=round(captured_pct, 2),
        )


# ---------------------------------------------------------------------------
# #167 MicroConsolidationTrigger
# ---------------------------------------------------------------------------


@dataclass
class ConsolidationDecision:
    should_trigger: bool
    reason: str
    verified_buffer_count: int
    wrong_accepted_count: int
    budget_s: float
    quarantined: bool
    dry_run: bool
    dispatch_payload: dict[str, Any] | None = None
    dispatch_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MicroConsolidationTrigger:
    """#167: 1.5s incremental GPU 0 WeightLab update every 25 verified fixes (WrongAcc == 0)."""

    def __init__(
        self,
        threshold_fixes: int = 25,
        budget_s: float = 1.5,
        min_cooldown_s: float = 30.0,
        weightlab_url: str = DEFAULT_WARM_WEIGHTLAB_URL,
        dry_run: bool = True,
        dispatch_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.threshold_fixes = threshold_fixes
        self.budget_s = budget_s
        self.min_cooldown_s = min_cooldown_s
        self.weightlab_url = weightlab_url.rstrip("/")
        self.dry_run = dry_run
        self.dispatch_fn = dispatch_fn
        self._buffer: list[dict[str, Any]] = []
        self.wrong_accepted_count = 0
        self.quarantined = False
        self.total_triggers = 0
        self.last_trigger_ts: float | None = None

    def ingest_fix(
        self,
        task_id: str,
        verified: bool,
        wrong_accepted: bool,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if wrong_accepted:
            self.wrong_accepted_count += 1
            self.quarantined = True
            return
        if verified:
            self._buffer.append(
                {
                    "task_id": task_id,
                    "verified": True,
                    "wrong_accepted": False,
                    "payload": payload or {},
                }
            )

    def clear_quarantine(self, auditor_note: str) -> None:
        if not auditor_note.strip():
            raise ValueError("auditor_note required to clear WrongAcc quarantine")
        self.wrong_accepted_count = 0
        self.quarantined = False
        self._buffer.clear()

    def evaluate_and_maybe_trigger(
        self,
        gpu0_interactive_busy: bool = False,
        now_ts: float | None = None,
    ) -> ConsolidationDecision:
        now = time.time() if now_ts is None else now_ts

        # Strict fail-closed WrongAcc == 0 guard
        if self.quarantined or self.wrong_accepted_count > 0:
            return ConsolidationDecision(
                should_trigger=False,
                reason="BLOCKED_FAIL_CLOSED_WRONG_ACCEPTED_NONZERO",
                verified_buffer_count=len(self._buffer),
                wrong_accepted_count=self.wrong_accepted_count,
                budget_s=self.budget_s,
                quarantined=True,
                dry_run=self.dry_run,
            )

        if len(self._buffer) < self.threshold_fixes:
            return ConsolidationDecision(
                should_trigger=False,
                reason=f"ACCUMULATING_{len(self._buffer)}_OF_{self.threshold_fixes}",
                verified_buffer_count=len(self._buffer),
                wrong_accepted_count=0,
                budget_s=self.budget_s,
                quarantined=False,
                dry_run=self.dry_run,
            )

        if gpu0_interactive_busy:
            return ConsolidationDecision(
                should_trigger=False,
                reason="DEFERRED_GPU0_INTERACTIVE_BUSY",
                verified_buffer_count=len(self._buffer),
                wrong_accepted_count=0,
                budget_s=self.budget_s,
                quarantined=False,
                dry_run=self.dry_run,
            )

        if (
            self.last_trigger_ts is not None
            and (now - self.last_trigger_ts) < self.min_cooldown_s
        ):
            return ConsolidationDecision(
                should_trigger=False,
                reason="DEFERRED_COOLDOWN",
                verified_buffer_count=len(self._buffer),
                wrong_accepted_count=0,
                budget_s=self.budget_s,
                quarantined=False,
                dry_run=self.dry_run,
            )

        batch = self._buffer[: self.threshold_fixes]
        payload = {
            "schema": "axon.weightlab.micro_consolidation/1",
            "target_device": "cuda:0",
            "max_duration_s": self.budget_s,
            "num_verified_fixes": len(batch),
            "wrong_accepted_count": 0,
            "task_ids": [item["task_id"] for item in batch],
            "endpoint": f"{self.weightlab_url}/train",
        }

        dispatch_res: dict[str, Any]
        if self.dispatch_fn is not None:
            dispatch_res = self.dispatch_fn(payload)
        elif self.dry_run:
            dispatch_res = {"status": "dry_run_planned", "ok": True}
        else:  # pragma: no cover
            req = urllib.request.Request(
                payload["endpoint"],
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.budget_s + 2.0) as resp:
                dispatch_res = json.loads(resp.read().decode("utf-8"))

        self._buffer = self._buffer[self.threshold_fixes :]
        self.total_triggers += 1
        self.last_trigger_ts = now
        return ConsolidationDecision(
            should_trigger=True,
            reason="TRIGGERED_MICRO_CONSOLIDATION",
            verified_buffer_count=len(self._buffer),
            wrong_accepted_count=0,
            budget_s=self.budget_s,
            quarantined=False,
            dry_run=self.dry_run,
            dispatch_payload=payload,
            dispatch_result=dispatch_res,
        )


# ---------------------------------------------------------------------------
# #168 OrthogonalSubspaceLoraMerger
# ---------------------------------------------------------------------------


@dataclass
class OrthogonalMergeReport:
    domains: list[str]
    merged_shape: tuple[int, int]
    merged_rank: int
    ties_density: float
    max_cross_interference: float
    orthogonality_verified: bool
    per_pair_interference: dict[str, float]
    retained_energy_by_domain: dict[str, float]
    A_merged: np.ndarray = field(repr=False)
    B_merged: np.ndarray = field(repr=False)
    delta_merged: np.ndarray = field(repr=False)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "domains": self.domains,
            "merged_shape": list(self.merged_shape),
            "merged_rank": self.merged_rank,
            "ties_density": self.ties_density,
            "max_cross_interference": self.max_cross_interference,
            "orthogonality_verified": self.orthogonality_verified,
            "per_pair_interference": self.per_pair_interference,
            "retained_energy_by_domain": self.retained_energy_by_domain,
        }


class OrthogonalSubspaceLoraMerger:
    """#168: SVD-guided orthogonal subspace projection + TIES merging across domain LoRAs."""

    def __init__(
        self,
        ties_density: float = 0.5,
        orthogonality_tol: float = 1e-6,
    ) -> None:
        if not (0.0 < ties_density <= 1.0):
            raise ValueError("ties_density must be in (0, 1]")
        self.ties_density = ties_density
        self.orthogonality_tol = orthogonality_tol

    @staticmethod
    def _ties_trim_and_elect(
        deltas: dict[str, np.ndarray], density: float
    ) -> dict[str, np.ndarray]:
        """TIES Step 1-2: magnitude trim per task + sign consensus election."""
        trimmed: dict[str, np.ndarray] = {}
        for name, mat in deltas.items():
            flat_abs = np.abs(mat).reshape(-1)
            if density < 1.0 and flat_abs.size > 0:
                k = max(1, int(math.ceil(flat_abs.size * density)))
                thresh = np.partition(flat_abs, flat_abs.size - k)[flat_abs.size - k]
                mask = np.abs(mat) >= thresh
                trimmed[name] = np.where(mask, mat, 0.0)
            else:
                trimmed[name] = mat.copy()

        # Elect dominant sign across tasks
        total_sum = np.zeros_like(next(iter(trimmed.values())))
        for mat in trimmed.values():
            total_sum += mat
        elected_sign = np.sign(total_sum)
        elected_sign = np.where(elected_sign == 0.0, 1.0, elected_sign)

        aligned: dict[str, np.ndarray] = {}
        for name, mat in trimmed.items():
            # Keep entries matching elected sign (or where entry was the sole nonzero)
            aligned[name] = np.where(np.sign(mat) == elected_sign, mat, 0.0)
        return aligned

    def merge(
        self,
        domain_loras: dict[str, tuple[np.ndarray, np.ndarray]],
        priority_order: Sequence[str] | None = None,
        domain_weights: dict[str, float] | None = None,
        max_merged_rank: int | None = None,
    ) -> OrthogonalMergeReport:
        """Merge domain LoRAs {(A_d, B_d)} with DeltaW_d = B_d @ A_d.

        Each domain's TIES-filtered delta is projected onto the orthogonal
        complement of all higher-priority domains' right singular subspaces,
        guaranteeing `< 1e-6` interference on prior domain activation subspaces.
        """
        if not domain_loras:
            raise ValueError("domain_loras cannot be empty")
        order = list(priority_order) if priority_order else list(domain_loras.keys())
        weights = domain_weights or {d: 1.0 for d in order}

        raw_deltas: dict[str, np.ndarray] = {}
        domain_ranks: dict[str, int] = {}
        for d in order:
            a_mat, b_mat = domain_loras[d]
            a_arr = np.asarray(a_mat, dtype=np.float64)
            b_arr = np.asarray(b_mat, dtype=np.float64)
            # Support standard (r, d_in) and (d_out, r)
            raw_deltas[d] = b_arr @ a_arr
            domain_ranks[d] = int(min(a_arr.shape[0], b_arr.shape[1]))

        # Step 1: TIES trim & elect sign
        ties_deltas = self._ties_trim_and_elect(raw_deltas, self.ties_density)

        # Step 2: Sequential SVD orthogonal subspace projection
        d_out, d_in = next(iter(raw_deltas.values())).shape
        basis_cols: list[np.ndarray] = []  # orthonormal columns in R^{d_in}
        domain_subspaces: dict[str, np.ndarray] = {}
        orth_deltas: dict[str, np.ndarray] = {}
        retained_energy: dict[str, float] = {}

        for d in order:
            # Re-project TIES-filtered delta back to intrinsic LoRA rank r_d so
            # elementwise sparsity doesn't inflate subspace rank to full d_in.
            r_target = max(1, domain_ranks[d])
            delta_ties = ties_deltas[d]
            if np.linalg.norm(delta_ties) < 1e-12:
                delta_ties = raw_deltas[d]
            u_t, s_t, vt_t = np.linalg.svd(delta_ties, full_matrices=False)
            k_t = min(r_target, int(np.sum(s_t > 1e-12)))
            delta = (u_t[:, :k_t] * s_t[:k_t]) @ vt_t[:k_t, :] if k_t > 0 else delta_ties
            orig_norm = float(np.linalg.norm(delta))

            # Project onto orthogonal complement of accumulated input subspace Q
            if basis_cols:
                q_mat = np.column_stack(basis_cols)  # (d_in, r_acc)
                # Double Gram-Schmidt projection for machine-precision (<1e-15) orthogonality
                delta_orth = delta - (delta @ q_mat) @ q_mat.T
                delta_orth = delta_orth - (delta_orth @ q_mat) @ q_mat.T
            else:
                delta_orth = delta.copy()

            # Extract principal rank-r_d right singular subspace V_d of delta_orth
            u_o, s_vals, vt = np.linalg.svd(delta_orth, full_matrices=False)
            tol = max(s_vals[0] * 1e-10, 1e-12) if s_vals.size else 1e-12
            eff_rank = min(r_target, int(np.sum(s_vals > tol)))
            if eff_rank > 0:
                v_d = vt[:eff_rank].T  # (d_in, eff_rank)
                # Re-orthogonalize v_d against existing basis_cols
                if basis_cols:
                    q_mat = np.column_stack(basis_cols)
                    v_d = v_d - q_mat @ (q_mat.T @ v_d)
                    v_d = v_d - q_mat @ (q_mat.T @ v_d)
                    v_d, _ = np.linalg.qr(v_d, mode="reduced")
                # Restrict delta_orth cleanly onto its own orthonormal subspace v_d
                delta_orth = (delta_orth @ v_d) @ v_d.T
                domain_subspaces[d] = v_d
                for col_i in range(v_d.shape[1]):
                    col = v_d[:, col_i]
                    nrm = float(np.linalg.norm(col))
                    if nrm > 1e-10:
                        basis_cols.append(col / nrm)
            else:
                domain_subspaces[d] = np.zeros((d_in, 0), dtype=np.float64)

            orth_norm = float(np.linalg.norm(delta_orth))
            retained_energy[d] = round(
                (orth_norm / orig_norm) if orig_norm > 1e-12 else 0.0, 6
            )
            orth_deltas[d] = delta_orth

        # Verify pairwise cross-subspace interference: ||DeltaW_j_orth @ V_i||_F / ||DeltaW_j_orth||_F
        per_pair: dict[str, float] = {}
        max_interf = 0.0
        for i, d_i in enumerate(order):
            v_i = domain_subspaces[d_i]
            if v_i.shape[1] == 0:
                continue
            for j, d_j in enumerate(order):
                if i == j:
                    continue
                dw_j = orth_deltas[d_j]
                denom = float(np.linalg.norm(dw_j))
                if denom < 1e-12:
                    interf = 0.0
                else:
                    interf = float(np.linalg.norm(dw_j @ v_i) / denom)
                per_pair[f"{d_j}_on_{d_i}"] = interf
                if interf > max_interf:
                    max_interf = interf

        # Combine weighted orthogonal deltas
        merged = np.zeros((d_out, d_in), dtype=np.float64)
        for d in order:
            merged += float(weights.get(d, 1.0)) * orth_deltas[d]

        # Re-factorize into compact (A_merged, B_merged) via truncated SVD
        u_m, s_m, vt_m = np.linalg.svd(merged, full_matrices=False)
        nz_rank = int(np.sum(s_m > 1e-10))
        rank = min(nz_rank, max_merged_rank) if max_merged_rank else nz_rank
        rank = max(1, rank)
        sqrt_s = np.sqrt(s_m[:rank])
        b_merged = (u_m[:, :rank] * sqrt_s[None, :]).astype(np.float32)
        a_merged = (sqrt_s[:, None] * vt_m[:rank, :]).astype(np.float32)

        return OrthogonalMergeReport(
            domains=order,
            merged_shape=(d_out, d_in),
            merged_rank=rank,
            ties_density=self.ties_density,
            max_cross_interference=max_interf,
            orthogonality_verified=bool(max_interf < self.orthogonality_tol),
            per_pair_interference=per_pair,
            retained_energy_by_domain=retained_energy,
            A_merged=a_merged,
            B_merged=b_merged,
            delta_merged=merged.astype(np.float32),
        )


# ---------------------------------------------------------------------------
# #169 CudaIpcEditSwapProtocol
# ---------------------------------------------------------------------------


@dataclass
class CudaIpcTensorDescriptor:
    tensor_name: str
    shape: list[int]
    dtype: str
    nbytes: int
    device_index: int
    ipc_handle_b64: str
    storage_offset_bytes: int
    tensor_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CudaIpcEditSwapEnvelope:
    schema: str
    swap_id: str
    source_service: str
    target_service: str
    target_port: int
    base_model_id: str
    adapter_version: str
    device_index: int
    created_ts_unix: float
    ttl_s: float
    tensors: list[CudaIpcTensorDescriptor]
    manifest_sha256: str
    allow_gpu1_prod: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tensors"] = [t.to_dict() for t in self.tensors]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CudaIpcEditSwapEnvelope":
        tensors = [CudaIpcTensorDescriptor(**t) for t in data["tensors"]]
        return cls(
            schema=data["schema"],
            swap_id=data["swap_id"],
            source_service=data["source_service"],
            target_service=data["target_service"],
            target_port=int(data["target_port"]),
            base_model_id=data["base_model_id"],
            adapter_version=data["adapter_version"],
            device_index=int(data["device_index"]),
            created_ts_unix=float(data["created_ts_unix"]),
            ttl_s=float(data["ttl_s"]),
            tensors=tensors,
            manifest_sha256=data["manifest_sha256"],
            allow_gpu1_prod=bool(data.get("allow_gpu1_prod", False)),
        )


@dataclass
class IpcVerifyResult:
    ok: bool
    state: str
    reasons: list[str]
    verified_tensors: int
    total_nbytes: int
    manifest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CudaIpcEditSwapProtocol:
    """#169: Zero-copy CUDA IPC handle handoff + SHA-256 verification (warm_weightlab -> cered)."""

    SCHEMA = "axon.cuda_ipc.editswap/1"
    CUDA_IPC_HANDLE_BYTES = 64

    @classmethod
    def _compute_manifest_sha256(
        cls,
        swap_id: str,
        source_service: str,
        target_service: str,
        target_port: int,
        base_model_id: str,
        adapter_version: str,
        device_index: int,
        tensors: Sequence[CudaIpcTensorDescriptor],
    ) -> str:
        canonical_payload = {
            "schema": cls.SCHEMA,
            "swap_id": swap_id,
            "source_service": source_service,
            "target_service": target_service,
            "target_port": target_port,
            "base_model_id": base_model_id,
            "adapter_version": adapter_version,
            "device_index": device_index,
            "tensors": sorted([t.to_dict() for t in tensors], key=lambda x: x["tensor_name"]),
        }
        return _sha256_bytes(_canonical_json_bytes(canonical_payload))

    @classmethod
    def pack_tensor_descriptor(
        cls,
        tensor_name: str,
        tensor_array: np.ndarray,
        device_index: int = 0,
        raw_ipc_handle: bytes | None = None,
        storage_offset_bytes: int = 0,
    ) -> CudaIpcTensorDescriptor:
        arr = np.ascontiguousarray(tensor_array)
        raw_bytes = arr.tobytes()
        t_sha = _sha256_bytes(raw_bytes)
        if raw_ipc_handle is None:
            # Deterministic 64-byte handle digest when running outside live CUDA IPC runtime
            h1 = hashlib.sha256(f"ipc:{device_index}:{tensor_name}:{t_sha}".encode()).digest()
            h2 = hashlib.sha256(h1 + b":cudaIpcMemHandle_t").digest()
            raw_ipc_handle = h1 + h2
        if len(raw_ipc_handle) != cls.CUDA_IPC_HANDLE_BYTES:
            raise ValueError(
                f"CUDA IPC handle must be exactly {cls.CUDA_IPC_HANDLE_BYTES} bytes"
            )
        return CudaIpcTensorDescriptor(
            tensor_name=tensor_name,
            shape=list(arr.shape),
            dtype=str(arr.dtype),
            nbytes=len(raw_bytes),
            device_index=device_index,
            ipc_handle_b64=base64.b64encode(raw_ipc_handle).decode("ascii"),
            storage_offset_bytes=storage_offset_bytes,
            tensor_sha256=t_sha,
        )

    @classmethod
    def create_envelope(
        cls,
        tensors_map: dict[str, np.ndarray],
        base_model_id: str,
        adapter_version: str,
        device_index: int = 0,
        target_port: int = 18400,
        ttl_s: float = 30.0,
        source_service: str = "warm_weightlab_daemon",
        target_service: str = "cered",
        now_ts: float | None = None,
    ) -> CudaIpcEditSwapEnvelope:
        if target_port == LIVE_GPU1_PROD_PORT:
            raise ValueError(
                f"SAFETY VIOLATION: EditSwap must NEVER target live GPU 1 prod port :{LIVE_GPU1_PROD_PORT}"
            )
        ts = time.time() if now_ts is None else now_ts
        descriptors = [
            cls.pack_tensor_descriptor(name, arr, device_index=device_index)
            for name, arr in sorted(tensors_map.items())
        ]
        swap_seed = f"{base_model_id}:{adapter_version}:{device_index}:{ts:.6f}"
        swap_id = "swap-" + _sha256_bytes(swap_seed.encode("utf-8"))[:16]
        manifest_sha = cls._compute_manifest_sha256(
            swap_id=swap_id,
            source_service=source_service,
            target_service=target_service,
            target_port=target_port,
            base_model_id=base_model_id,
            adapter_version=adapter_version,
            device_index=device_index,
            tensors=descriptors,
        )
        return CudaIpcEditSwapEnvelope(
            schema=cls.SCHEMA,
            swap_id=swap_id,
            source_service=source_service,
            target_service=target_service,
            target_port=target_port,
            base_model_id=base_model_id,
            adapter_version=adapter_version,
            device_index=device_index,
            created_ts_unix=ts,
            ttl_s=ttl_s,
            tensors=descriptors,
            manifest_sha256=manifest_sha,
            allow_gpu1_prod=False,
        )

    @classmethod
    def verify_envelope(
        cls,
        envelope: CudaIpcEditSwapEnvelope,
        received_tensors: dict[str, np.ndarray] | None = None,
        now_ts: float | None = None,
    ) -> IpcVerifyResult:
        reasons: list[str] = []
        now = time.time() if now_ts is None else now_ts

        if envelope.schema != cls.SCHEMA:
            reasons.append(f"invalid_schema:{envelope.schema}")
        if envelope.target_port == LIVE_GPU1_PROD_PORT or envelope.allow_gpu1_prod:
            reasons.append("blocked_live_gpu1_prod_target")
        if (now - envelope.created_ts_unix) > envelope.ttl_s:
            reasons.append("envelope_ttl_expired")
        if not envelope.tensors:
            reasons.append("empty_tensor_list")

        expected_manifest = cls._compute_manifest_sha256(
            swap_id=envelope.swap_id,
            source_service=envelope.source_service,
            target_service=envelope.target_service,
            target_port=envelope.target_port,
            base_model_id=envelope.base_model_id,
            adapter_version=envelope.adapter_version,
            device_index=envelope.device_index,
            tensors=envelope.tensors,
        )
        if envelope.manifest_sha256 != expected_manifest:
            reasons.append("manifest_sha256_mismatch")

        total_bytes = 0
        verified_count = 0
        for desc in envelope.tensors:
            try:
                raw_handle = base64.b64decode(desc.ipc_handle_b64.encode("ascii"), validate=True)
                if len(raw_handle) != cls.CUDA_IPC_HANDLE_BYTES:
                    reasons.append(f"invalid_ipc_handle_len:{desc.tensor_name}")
            except Exception:
                reasons.append(f"invalid_ipc_handle_b64:{desc.tensor_name}")

            if desc.device_index != envelope.device_index:
                reasons.append(f"device_mismatch:{desc.tensor_name}")

            total_bytes += desc.nbytes
            if received_tensors is not None:
                if desc.tensor_name not in received_tensors:
                    reasons.append(f"missing_tensor:{desc.tensor_name}")
                else:
                    arr = np.ascontiguousarray(received_tensors[desc.tensor_name])
                    actual_sha = _sha256_bytes(arr.tobytes())
                    if actual_sha != desc.tensor_sha256:
                        reasons.append(f"tensor_sha256_mismatch:{desc.tensor_name}")
                    elif list(arr.shape) != desc.shape:
                        reasons.append(f"tensor_shape_mismatch:{desc.tensor_name}")
                    else:
                        verified_count += 1
            else:
                verified_count += 1

        ok = len(reasons) == 0
        return IpcVerifyResult(
            ok=ok,
            state="VERIFIED_READY_TO_COMMIT" if ok else "REJECTED",
            reasons=reasons,
            verified_tensors=verified_count,
            total_nbytes=total_bytes,
            manifest_sha256=envelope.manifest_sha256,
        )


# ---------------------------------------------------------------------------
# #170 CurriculumFrontierSampler
# ---------------------------------------------------------------------------


@dataclass
class TaskCurriculumState:
    task_id: str
    passes: int = 0
    attempts: int = 0
    prior_alpha: float = 1.0
    prior_beta: float = 1.0

    @property
    def empirical_pass_rate(self) -> float:
        return (self.passes / float(self.attempts)) if self.attempts > 0 else 0.5

    @property
    def smoothed_pass_rate(self) -> float:
        return (self.passes + self.prior_alpha) / float(
            self.attempts + self.prior_alpha + self.prior_beta
        )


class CurriculumFrontierSampler:
    """#170: `p * (1 - p)` variance-weighted replay sampler skipping saturated easy tasks."""

    def __init__(
        self,
        saturation_threshold: float = 0.95,
        min_attempts_for_skip: int = 3,
        hard_exploration_floor: float = 0.02,
        use_empirical_after_min_attempts: bool = True,
    ) -> None:
        self.saturation_threshold = saturation_threshold
        self.min_attempts_for_skip = min_attempts_for_skip
        self.hard_exploration_floor = hard_exploration_floor
        self.use_empirical_after_min_attempts = use_empirical_after_min_attempts
        self.tasks: dict[str, TaskCurriculumState] = {}

    def register_task(
        self, task_id: str, passes: int = 0, attempts: int = 0
    ) -> None:
        self.tasks[task_id] = TaskCurriculumState(
            task_id=task_id, passes=passes, attempts=attempts
        )

    def update_outcome(self, task_id: str, passed: bool) -> None:
        st = self.tasks.setdefault(task_id, TaskCurriculumState(task_id=task_id))
        st.attempts += 1
        if passed:
            st.passes += 1

    def task_weight(self, task_id: str) -> float:
        st = self.tasks[task_id]
        # Saturated easy tasks are strictly skipped (weight == 0.0)
        if (
            st.attempts >= self.min_attempts_for_skip
            and st.empirical_pass_rate >= self.saturation_threshold
        ):
            return 0.0
        p = (
            st.empirical_pass_rate
            if (self.use_empirical_after_min_attempts and st.attempts >= self.min_attempts_for_skip)
            else st.smoothed_pass_rate
        )
        variance_weight = p * (1.0 - p)  # peaks at 0.25 when p == 0.5
        if variance_weight < self.hard_exploration_floor and p < self.saturation_threshold:
            return self.hard_exploration_floor
        return float(variance_weight)

    def sampling_probabilities(self) -> dict[str, float]:
        weights = {tid: self.task_weight(tid) for tid in self.tasks}
        total = sum(weights.values())
        if total <= 0.0:
            return {tid: 0.0 for tid in self.tasks}
        return {tid: w / total for tid, w in weights.items()}

    def sample_batch(
        self,
        batch_size: int,
        seed: int | None = None,
        replace: bool = True,
    ) -> list[str]:
        probs_map = self.sampling_probabilities()
        active_ids = [tid for tid, prob in probs_map.items() if prob > 0.0]
        if not active_ids:
            return []
        probs = np.array([probs_map[tid] for tid in active_ids], dtype=np.float64)
        probs /= probs.sum()
        rng = np.random.default_rng(seed)
        k = batch_size if replace else min(batch_size, len(active_ids))
        chosen = rng.choice(active_ids, size=k, replace=replace, p=probs)
        return [str(x) for x in chosen.tolist()]

    def frontier_summary(self) -> dict[str, Any]:
        probs = self.sampling_probabilities()
        skipped = sorted(
            tid for tid, p in probs.items() if p == 0.0
        )
        active = sorted(
            [(tid, round(p, 4), round(self.tasks[tid].empirical_pass_rate, 3)) for tid, p in probs.items() if p > 0.0],
            key=lambda x: -x[1],
        )
        return {
            "total_tasks": len(self.tasks),
            "active_frontier_tasks": len(active),
            "skipped_saturated_tasks": len(skipped),
            "skipped_task_ids": skipped,
            "top_frontier_tasks": active[:10],
        }


# ---------------------------------------------------------------------------
# Live Runner (`--run-live`)
# ---------------------------------------------------------------------------


def run_live_suite(
    trajectories_path: Path = DEFAULT_TRAJECTORIES_PATH,
    max_seq_len: int = 1024,
) -> dict[str, Any]:
    """Execute live read-only benchmarks across #161-#170."""
    results: dict[str, Any] = {
        "schema": "axon.weightlab_v3.live_report/1",
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "torch_available": _HAS_TORCH,
    }

    # #161 ChunkedCrossEntropyBenchmark
    ce = ChunkedCrossEntropyBenchmark(prefer_torch=True)
    ce_report = ce.benchmark(
        batch_size=4, seq_len=512, hidden_dim=128, vocab_size=32000, chunk_size=128
    )
    ce_grads = ce.verify_exact_gradients()
    results["#161_chunked_cross_entropy"] = {
        **ce_report.to_dict(),
        "grad_verification": ce_grads,
    }

    # #162 SequencePackerVarlen on REAL trajectories
    packer = SequencePackerVarlen(max_seq_len=max_seq_len)
    if trajectories_path.exists():
        pack_rep = packer.benchmark_jsonl(trajectories_path, max_seq_len=max_seq_len)
        results["#162_sequence_packer_varlen"] = {
            "source_file": str(trajectories_path),
            **pack_rep.summary_dict(),
        }
    else:
        results["#162_sequence_packer_varlen"] = {
            "error": f"trajectories file not found: {trajectories_path}"
        }

    # #163 MmapPreTokenizedCache on REAL trajectories (isolated temp dir)
    if trajectories_path.exists():
        with tempfile.TemporaryDirectory(prefix="axon_mmap_live_") as tmpdir:
            build_stats = MmapPreTokenizedCache.build_from_jsonl(
                trajectories_path, tmpdir
            )
            with MmapPreTokenizedCache.open(tmpdir, verify_checksum=True) as cache:
                load_bench = cache.benchmark_step_load(batch_size=32, num_steps=200)
            results["#163_mmap_pretokenized_cache"] = {
                "build": build_stats.to_dict(),
                "step_load_bench": load_bench,
            }

    # #164 Paged8BitOptimizerEstimator
    opt_est = Paged8BitOptimizerEstimator(block_size=256)
    qwen4b_adamw = opt_est.estimate_vram(4_000_000_000, "adamw", "Qwen3.5-4B")
    qwen4b_muon = opt_est.estimate_vram(4_000_000_000, "muon", "Qwen3.5-4B")
    qwen38_adamw = opt_est.estimate_vram(38_000_000_000, "adamw", "Qwen3.8-38B", paged_offload_fraction=0.5)
    rng = np.random.default_rng(42)
    sample_state = rng.standard_normal((1024, 256)).astype(np.float32) * 0.05
    qstate = opt_est.quantizer.quantize(sample_state)
    restored = opt_est.quantizer.dequantize(qstate)
    rmse = float(np.sqrt(np.mean((sample_state - restored) ** 2)))
    rel_rmse_pct = round(rmse / float(np.std(sample_state)) * 100.0, 4)
    results["#164_paged_8bit_optimizer"] = {
        "qwen35_4b_adamw": qwen4b_adamw.to_dict(),
        "qwen35_4b_muon": qwen4b_muon.to_dict(),
        "qwen38_38b_paged_adamw": qwen38_adamw.to_dict(),
        "quantizer_rel_rmse_pct": rel_rmse_pct,
        "quantizer_compression_x": round(sample_state.nbytes / qstate.nbytes, 2),
    }

    # #165 RolloutRefLogprobCache
    ref_cache = RolloutRefLogprobCache()
    for i in range(10):
        toks = list(range(100 + i, 164 + i))
        ref_lp = -np.abs(rng.standard_normal(len(toks)).astype(np.float32))
        ref_cache.record_rollout(f"t-{i}", f"ph-{i}", toks, ref_lp, "Qwen3.5-4B")
        ref_cache.compute_dapo_step_terms(
            f"ph-{i}", toks, "Qwen3.5-4B", ref_lp - 0.02, 1.0, [0.0, 1.0, 0.5, 1.0]
        )
    results["#165_rollout_ref_logprob_cache"] = ref_cache.stats()

    # #166 SelectiveLayerLoraSelector
    selector = SelectiveLayerLoraSelector(num_layers=36, top_k=8)
    layer_norms = {i: float(0.1 + (2.5 if i in (2, 7, 14, 18, 22, 27, 31, 34) else 0.05 * (i % 4))) for i in range(36)}
    selector.update_from_grad_norms(layer_norms)
    results["#166_selective_layer_lora"] = selector.select().to_dict()

    # #167 MicroConsolidationTrigger (dry_run=True)
    trig = MicroConsolidationTrigger(threshold_fixes=25, budget_s=1.5, dry_run=True)
    for i in range(25):
        trig.ingest_fix(f"verified-fix-{i}", verified=True, wrong_accepted=False)
    results["#167_micro_consolidation_trigger"] = trig.evaluate_and_maybe_trigger().to_dict()

    # #168 OrthogonalSubspaceLoraMerger (Rust, TypeScript, Python)
    merger = OrthogonalSubspaceLoraMerger(ties_density=0.6)
    loras = {
        "rust": (rng.standard_normal((4, 64)) * 0.1, rng.standard_normal((64, 4)) * 0.1),
        "typescript": (rng.standard_normal((4, 64)) * 0.1, rng.standard_normal((64, 4)) * 0.1),
        "python": (rng.standard_normal((4, 64)) * 0.1, rng.standard_normal((64, 4)) * 0.1),
    }
    merge_rep = merger.merge(loras, priority_order=["rust", "typescript", "python"])
    results["#168_orthogonal_subspace_lora_merger"] = merge_rep.summary_dict()

    # #169 CudaIpcEditSwapProtocol
    ipc_tensors = {
        "model.layers.31.mlp.down_proj.lora_A": merge_rep.A_merged,
        "model.layers.31.mlp.down_proj.lora_B": merge_rep.B_merged,
    }
    env = CudaIpcEditSwapProtocol.create_envelope(
        ipc_tensors,
        base_model_id="Qwen3.5-4B@851bf6e8",
        adapter_version="v3-ortho-001",
        device_index=0,
        target_port=18400,
    )
    ver = CudaIpcEditSwapProtocol.verify_envelope(env, received_tensors=ipc_tensors)
    results["#169_cuda_ipc_editswap"] = {
        "swap_id": env.swap_id,
        "verify": ver.to_dict(),
    }

    # #170 CurriculumFrontierSampler
    sampler = CurriculumFrontierSampler()
    sampler.register_task("easy_reverse_js", passes=10, attempts=10)
    sampler.register_task("easy_json_parse", passes=19, attempts=20)
    sampler.register_task("frontier_rust_borrow", passes=5, attempts=10)
    sampler.register_task("frontier_ts_generics", passes=4, attempts=10)
    sampler.register_task("hard_cuda_kernel", passes=1, attempts=10)
    results["#170_curriculum_frontier_sampler"] = sampler.frontier_summary()

    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WeightLab v3 Accelerator Suite (#161-#170)")
    parser.add_argument("--run-live", action="store_true", help="Run live read-only benchmarks")
    parser.add_argument(
        "--trajectories",
        type=Path,
        default=DEFAULT_TRAJECTORIES_PATH,
        help="Path to trainloop_verified_trajectories.jsonl",
    )
    parser.add_argument("--max-seq-len", type=int, default=1024, help="Max sequence length for packing")
    args = parser.parse_args(argv)

    if args.run_live:
        rep = run_live_suite(trajectories_path=args.trajectories, max_seq_len=args.max_seq_len)
        print(json.dumps(rep, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
