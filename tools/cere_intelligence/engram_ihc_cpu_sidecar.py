#!/usr/bin/env python3
"""Zero-GPU-VRAM CPU-RAM Engram + 4-stream IHC sidecar (Hy4.1-flash `engram_layer` mirror).

Prime-hashed 2-gram / 3-gram O(1) CPU embedding lookup, query-key gated
retrieval, and 4-stream (hc_mult=4) residual fusion whose per-stream scales
start at exactly zero -- attaching to any frozen backbone is exact identity.
Pure CPU: zero CUDA tensors, zero GPU VRAM allocation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_metal_rsi_accel = None
try:
    _mg_dir = Path(__file__).resolve().parent.parent / "metalgym"
    if _mg_dir.is_dir() and str(_mg_dir) not in sys.path:
        sys.path.insert(0, str(_mg_dir))
    import metal_rsi_accel as _metal_rsi_accel  # noqa: PLC0415
except Exception:
    _metal_rsi_accel = None

SCHEMA = "axon.engram_ihc_cpu_sidecar/1"
# 8 distinct odd primes (one per lookup head) for collision-resistant n-gram hashing.
PRIMES = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049)
_HASH_MULT_A = 1315423911
_HASH_MULT_B = 2654435761
_HASH_MULT_C = 2246822519


def _hash2(a: torch.Tensor, b: torch.Tensor, bucket_prime: int, head: int) -> torch.Tensor:
    salt = (head + 1) * 97
    return ((a * (_HASH_MULT_A + salt) ^ b * (_HASH_MULT_B + salt)).remainder(bucket_prime)).long()


def _hash3(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, bucket_prime: int, head: int
) -> torch.Tensor:
    salt = (head + 1) * 193
    mixed = (
        a * (_HASH_MULT_A + salt)
        ^ b * (_HASH_MULT_B + salt)
        ^ c * (_HASH_MULT_C + salt)
    )
    return mixed.remainder(bucket_prime).long()


class EngramIHCCPUSidecar(nn.Module):
    """CPU-RAM Engram (prime-hashed 2/3-gram tables) + 4-stream IHC gated residual fusion."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 64,
        n_heads: int = 8,
        hc_mult: int = 4,
        primes: tuple[int, ...] = PRIMES,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if len(primes) < n_heads:
            raise ValueError(f"need at least {n_heads} primes, got {len(primes)}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.hc_mult = hc_mult
        self.d_head = d_model // n_heads
        self.primes = tuple(int(p) for p in primes[:n_heads])

        self.tables_2gram = nn.ModuleList(
            [nn.Embedding(p, self.d_head) for p in self.primes]
        )
        self.tables_3gram = nn.ModuleList(
            [nn.Embedding(p, self.d_head) for p in self.primes]
        )
        self.lookup_per_head_norms = nn.ModuleList(
            [nn.LayerNorm(self.d_head) for _ in range(n_heads)]
        )

        # Hy4.1-flash engram_layer IHC-aligned query/key gating per stream (hc_mult=4).
        self.norm_query = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(hc_mult)])
        self.norm_key = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(hc_mult)])
        self.key_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(hc_mult)])
        self.value_proj = nn.Linear(d_model, d_model)
        self.unified_pre_gamma = nn.Parameter(torch.ones(d_model))
        self.unified_per_hc_scales = nn.Parameter(torch.zeros(hc_mult))
        self.predict_head = nn.Linear(d_model, vocab_size, bias=False)
        self.gate_device = torch.device("cpu")
        self.to("cpu")

    def to_split_tier(self, gate_device) -> "EngramIHCCPUSidecar":
        """Move only compact IHC gating/projection submodules to ``gate_device``.

        ``tables_2gram`` / ``tables_3gram`` stay strictly pinned to CPU float32
        (zero GPU VRAM for the huge n-gram tables); everything else runs on the
        gate device (CPU in pure-CPU mode, GPU 0 in split-tier mode).
        """
        self.gate_device = torch.device(gate_device)
        for mod in (
            self.lookup_per_head_norms, self.norm_query, self.norm_key,
            self.key_projs, self.value_proj, self.predict_head,
        ):
            mod.to(self.gate_device)
        self.unified_pre_gamma.data = self.unified_pre_gamma.data.to(self.gate_device)
        self.unified_per_hc_scales.data = self.unified_per_hc_scales.data.to(self.gate_device)
        self.tables_2gram.to("cpu")
        self.tables_3gram.to("cpu")
        for emb in list(self.tables_2gram) + list(self.tables_3gram):
            emb.weight.data = emb.weight.data.to("cpu", dtype=torch.float32)
        return self

    def _metal_raw(self, ids: torch.Tensor):
        """Metal fast-path raw [B, T, n_heads, d_head] gather, or None."""
        if self.training or torch.is_grad_enabled() or _metal_rsi_accel is None:
            return None
        if not all(t.weight.dtype == torch.float32 and t.weight.device.type == "cpu"
                   for t in list(self.tables_2gram) + list(self.tables_3gram)):
            return None
        try:
            accel = _metal_rsi_accel.get_metal_rsi_accel()
            if not accel.available:
                return None
            ver = tuple(t.weight._version for t in self.tables_2gram) + tuple(
                t.weight._version for t in self.tables_3gram)
            cache = getattr(self, "_metal_table_cache", None)
            if cache is None or cache[0] != ver:
                t2 = np.ascontiguousarray(torch.cat([t.weight.detach() for t in self.tables_2gram], dim=0).numpy(), dtype=np.float32)
                t3 = np.ascontiguousarray(torch.cat([t.weight.detach() for t in self.tables_3gram], dim=0).numpy(), dtype=np.float32)
                offsets = np.cumsum([0, *self.primes[:-1]], dtype=np.uintp)
                self._metal_table_cache = (ver, t2, t3, offsets, np.asarray(self.primes, dtype=np.int64))
            _, t2, t3, offsets, primes_np = self._metal_table_cache
            gathered = accel.engram_ngram_gather_f32_numpy(ids, int(ids.shape[1]), t2, t3, offsets, primes_np, self.n_heads, self.d_head)
            return None if gathered is None else torch.from_numpy(gathered)
        except Exception:
            return None

    def _lookup_raw_cpu(self, ids_cpu: torch.Tensor) -> torch.Tensor:
        """Raw unnormalized head lookups [B, T, n_heads, d_head] on CPU."""
        if ids_cpu.device.type != "cpu":
            ids_cpu = ids_cpu.to("cpu")
        ids_cpu = ids_cpu.long()
        raw = self._metal_raw(ids_cpu)
        if raw is not None:
            return raw
        seq_len = ids_cpu.shape[1]
        prev1 = F.pad(ids_cpu[:, :-1], (1, 0), value=0) if seq_len > 1 else torch.zeros_like(ids_cpu)
        prev2 = F.pad(ids_cpu[:, :-2], (2, 0), value=0) if seq_len > 2 else torch.zeros_like(ids_cpu)
        heads = []
        for h, prime in enumerate(self.primes):
            v2 = self.tables_2gram[h](_hash2(prev1, ids_cpu, prime, h))
            v3 = self.tables_3gram[h](_hash3(prev2, prev1, ids_cpu, prime, h))
            heads.append(0.5 * (v2 + v3))
        return torch.stack(heads, dim=2)

    def lookup_pytorch(self, ids: torch.Tensor) -> torch.Tensor:
        """Pure-PyTorch reference causal O(1) prime-hashed 2-gram + 3-gram lookup -> [B, T, d_model]."""
        if ids.device.type != "cpu":
            raise ValueError("EngramIHCCPUSidecar is strictly CPU-only")
        ids = ids.long()
        seq_len = ids.shape[1]
        prev1 = (
            F.pad(ids[:, :-1], (1, 0), value=0)
            if seq_len > 1
            else torch.zeros_like(ids)
        )
        prev2 = (
            F.pad(ids[:, :-2], (2, 0), value=0)
            if seq_len > 2
            else torch.zeros_like(ids)
        )
        heads: list[torch.Tensor] = []
        for h, p in enumerate(self.primes):
            v2 = self.tables_2gram[h](_hash2(prev1, ids, p, h))
            v3 = self.tables_3gram[h](_hash3(prev2, prev1, ids, p, h))
            heads.append(self.lookup_per_head_norms[h](0.5 * (v2 + v3)))
        return torch.cat(heads, dim=-1)

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Causal O(1) prime-hashed 2-gram + 3-gram CPU-table lookup -> [B, T, d_model] on gate_device.

        Huge n-gram tables stay strictly in CPU RAM (0 GPU VRAM). In split-tier GPU mode, only
        the compact retrieved embedding is moved one-way to `gate_device` (`non_blocking=True`)
        and normalized on `gate_device` with zero GPU->CPU hidden-state copy.
        """
        target_dev = self.value_proj.weight.device
        ids_cpu = ids.detach().to("cpu", dtype=torch.long) if ids.device.type != "cpu" else ids.long()
        raw = self._lookup_raw_cpu(ids_cpu)  # [B, T, n_heads, d_head] on CPU
        if target_dev.type != "cpu":
            raw = raw.to(device=target_dev, non_blocking=True)
        heads = [
            self.lookup_per_head_norms[h](raw[:, :, h, :])
            for h in range(self.n_heads)
        ]
        return torch.cat(heads, dim=-1)

    def forward(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        return_streams: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Fuse CPU-table Engram lookup into 4-stream IHC hidden state on `gate_device`.

        Accepts either `[B, T, hc_mult, d_model]` (native 4-stream IHC) or
        `[B, T, d_model]` (broadcast across streams and reduced back).
        Zero-initialized `unified_per_hc_scales` guarantees exact identity at init.
        """
        target_dev = self.value_proj.weight.device
        if self.tables_2gram[0].weight.device.type != "cpu" or self.tables_3gram[0].weight.device.type != "cpu":
            raise ValueError("EngramIHCCPUSidecar n-gram tables must stay strictly pinned on CPU")
        if hidden.device != target_dev:
            raise ValueError(
                f"hidden device ({hidden.device}) must match gate_device ({target_dev}); "
                "call to_split_tier(hidden.device) first"
            )
        retrieved = self.lookup(ids).to(dtype=hidden.dtype)
        val = self.value_proj(retrieved)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_head))
        pre_gamma = self.unified_pre_gamma.to(dtype=hidden.dtype)
        hc_scales = self.unified_per_hc_scales.to(dtype=hidden.dtype)
        deltas: list[torch.Tensor] = []

        if hidden.ndim == 4:
            if hidden.shape[2] != self.hc_mult:
                raise ValueError(
                    f"expected hc_mult={self.hc_mult} streams at dim 2, got {hidden.shape[2]}"
                )
            out_streams: list[torch.Tensor] = []
            for s in range(self.hc_mult):
                hs = hidden[:, :, s, :]
                q = self.norm_query[s](pre_gamma * hs)
                k = self.norm_key[s](self.key_projs[s](retrieved))
                alpha = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * inv_sqrt_d)
                delta = alpha * val
                deltas.append(delta)
                out_streams.append(hs + hc_scales[s] * delta)
            out = torch.stack(out_streams, dim=2)
            return (out, deltas) if return_streams else out

        if hidden.ndim != 3:
            raise ValueError(f"expected hidden of shape [B, T, D] or [B, T, H, D], got {tuple(hidden.shape)}")
        h_scaled = pre_gamma * hidden
        acc = torch.zeros_like(hidden)
        for s in range(self.hc_mult):
            q = self.norm_query[s](h_scaled)
            k = self.norm_key[s](self.key_projs[s](retrieved))
            alpha = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * inv_sqrt_d)
            delta = alpha * val
            deltas.append(delta)
            acc = acc + hc_scales[s] * delta
        out = hidden + acc
        return (out, deltas) if return_streams else out

    def predict(self, ids: torch.Tensor) -> torch.Tensor:
        return self.predict_head(self.lookup(ids))


def _last_token_recall(
    model: EngramIHCCPUSidecar, ctx: torch.Tensor, targets: torch.Tensor
) -> float:
    with torch.no_grad():
        pred = model.predict(ctx)[:, -1, :].argmax(dim=-1)
    return float((pred == targets).float().mean().item())


def run_self_test() -> dict[str, Any]:
    torch.default_generator.manual_seed(0)
    model = EngramIHCCPUSidecar(vocab_size=64, d_model=64, n_heads=8, hc_mult=4)
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert torch.equal(model.unified_per_hc_scales, torch.zeros(4))

    # (a) Zero-init exact identity across all 4 IHC streams (both [B,T,4,D] and [B,T,D])
    hidden_4 = torch.randn(2, 5, 4, 64)
    hidden_3 = torch.randn(2, 5, 64)
    ids = torch.randint(1, 64, (2, 5))
    out_4, deltas_4 = model(hidden_4, ids, return_streams=True)
    out_3, deltas_3 = model(hidden_3, ids, return_streams=True)
    assert len(deltas_4) == 4 and len(deltas_3) == 4
    max_abs_diff_4 = float((out_4 - hidden_4).abs().max().item())
    max_abs_diff_3 = float((out_3 - hidden_3).abs().max().item())
    max_abs_diff = max(max_abs_diff_4, max_abs_diff_3)
    assert max_abs_diff == 0.0, f"expected exact identity, got {max_abs_diff}"

    # (b) O(1) CPU lookup latency & @metal C-ABI parity vs PyTorch reference
    model.eval()
    batch_ids = torch.randint(1, 64, (64, 16))
    with torch.no_grad():
        ref_out = model.lookup_pytorch(batch_ids)
        metal_out = model.lookup(batch_ids)
        metal_parity_diff = float((ref_out - metal_out).abs().max().item())
    assert metal_parity_diff <= 1e-5, f"metal/pytorch engram parity drift: {metal_parity_diff}"
    model.lookup(batch_ids)  # warmup
    t0 = time.perf_counter()
    iters = 20
    with torch.no_grad():
        for _ in range(iters):
            model.lookup(batch_ids)
    latency_ms = (time.perf_counter() - t0) / iters * 1000.0
    assert latency_ms < 20.0, f"CPU lookup too slow: {latency_ms:.3f}ms"
    model.train()

    # (c) Leakage-free CPU adaptation on factual/code 2-gram & 3-gram associations:
    # Context has length 3; target token is NEVER the final context token.
    # 2-gram facts: (0, a, b) -> target; 3-gram facts: (a, b, c) -> target.
    fact_pairs: list[tuple[list[int], int]] = [
        ([0, 1, 2], 41),
        ([0, 3, 4], 42),
        ([0, 5, 6], 43),
        ([0, 7, 8], 44),
        ([0, 9, 10], 45),
        ([0, 11, 12], 46),
        ([0, 13, 14], 47),
        ([0, 15, 16], 48),
        ([1, 2, 17], 49),
        ([1, 2, 18], 50),
        ([3, 4, 19], 51),
        ([3, 4, 20], 52),
        ([5, 6, 21], 53),
        ([7, 8, 22], 54),
        ([9, 10, 23], 55),
        ([11, 12, 24], 56),
    ]
    ctx_t = torch.tensor([c for c, _ in fact_pairs], dtype=torch.long)
    tgt_t = torch.tensor([t for _, t in fact_pairs], dtype=torch.long)
    # Guard against accidental label leakage in test fixtures
    assert not bool((ctx_t[:, -1] == tgt_t).any().item())

    recall_before = _last_token_recall(model, ctx_t, tgt_t)
    params = (
        list(model.tables_2gram.parameters())
        + list(model.tables_3gram.parameters())
        + list(model.predict_head.parameters())
    )
    opt = torch.optim.Adam(params, lr=0.05)
    for _ in range(120):
        opt.zero_grad()
        logits = model.predict(ctx_t)[:, -1, :]
        loss = F.cross_entropy(logits, tgt_t)
        loss.backward()
        opt.step()

    recall_after = _last_token_recall(model, ctx_t, tgt_t)
    lift = recall_after - recall_before
    with torch.no_grad():
        wrong_acc = int((model.predict(ctx_t)[:, -1, :].argmax(dim=-1) != tgt_t).sum().item())
    assert lift > 0.30, f"expected recall lift > 0.30, got {recall_before} -> {recall_after}"
    assert wrong_acc == 0, f"expected WrongAcc == 0 on adapted facts, got {wrong_acc}"

    # Verify frozen-backbone 4-stream identity still holds exactly after Engram table updates
    out_4_after, _ = model(hidden_4, ids, return_streams=True)
    assert float((out_4_after - hidden_4).abs().max().item()) == 0.0

    # (d) Zero GPU VRAM allocations: 0 CUDA parameters and 0 bytes allocated on CUDA
    cuda_params = sum(1 for p in model.parameters() if p.device.type == "cuda")
    cuda_alloc_bytes = (
        int(torch.cuda.memory_allocated()) if torch.cuda.is_initialized() else 0
    )
    assert cuda_params == 0 and cuda_alloc_bytes == 0, (cuda_params, cuda_alloc_bytes)

    return {
        "ok": True,
        "schema": SCHEMA,
        "wrong_acc": wrong_acc,
        "identity_max_abs_diff": max_abs_diff,
        "metal_parity_max_abs_diff": metal_parity_diff,
        "lookup_latency_ms_per_batch64": round(latency_ms, 4),
        "recall_before": round(recall_before, 4),
        "recall_after": round(recall_after, 4),
        "recall_lift": round(lift, 4),
        "cuda_allocations": cuda_params,
        "cuda_allocated_bytes": cuda_alloc_bytes,
        "n_heads": model.n_heads,
        "hc_mult": model.hc_mult,
        "primes": list(model.primes),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-VRAM CPU-RAM Engram + 4-stream IHC sidecar")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic CPU self-test")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
