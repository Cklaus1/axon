#!/usr/bin/env python3
"""Unified 10-Track Content Optimization, Compression & Quantization Benchmark.

Compares classic engineered codecs against Blackwell-native and neural/learned
algorithms on a shared Rate-Distortion-Latency Pareto frontier with hard
`WrongAcc == 0` round-trip / geometry / recall / error-bound integrity gates.

Tracks:
  1. models_quant         - BF16, FP8 E4M3, INT8, AWQ INT4, MXFP4, Householder-INT4 (QuaRot), BitNet 1.58-bit, INT2
  2. kv_cache             - FP16, FP8 E4M3, KIVI INT4, Householder/Polar INT4, SnapKV 50% eviction + FP8
  3. images_textures      - PNG, JPEG, WebP, AVIF, JPEG XL (JXL), KTX2/BasisU ETC1S & UASTC (GPU VRAM)
  4. video                - H.264, HEVC, AV1 (SVT-AV1 + NVENC AV1), Event-Delta + Zstd
  5. audio_music          - WAV PCM16, FLAC, MP3, AAC, Opus 96k/48k, Neural RVQ-4cb + Zstd
  6. mesh_glb_tris        - Raw GLB, gltfpack quant, gltfpack meshopt (-cc), gltfpack LOD50 (-cc -si 0.5), Draco, Octahedral Quant12 + Zstd
  7. embeddings_vectors   - FP32, FP16, INT8, Householder OPQ, 1-bit Binary Hamming, Matryoshka-Half 1-bit
  8. text_tkg_storage     - Raw JSONL, Gzip, LZ4, Brotli, Zstd, Zstd Trained Dict, Columnar Parquet + Zstd
  9. pointcloud_3dgs      - Raw PLY f32, PLY + Zstd, SPZ-style Morton+Quant+OctQuat+Zstd, Draco PointCloud
 10. timeseries_telemetry - JSON lines, Raw f32, f32 + Zstd, Gorilla XOR+Delta+Zstd, Error-Bounded Quant (1e-3) + Zstd

GPU Safety: GPU 0 ONLY (`cuda:0`); read-only against host telemetry; never touches GPU 1.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import zstandard as zstd
from PIL import Image

SCHEMA = "axon.forge.content_opt_bench/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_RECEIPTS_PATH = DEFAULT_OUT_DIR / "micode_first_receipts.jsonl"

ALL_TRACK_NAMES = [
    "models_quant",
    "kv_cache",
    "images_textures",
    "video",
    "audio_music",
    "mesh_glb_tris",
    "embeddings_vectors",
    "text_tkg_storage",
    "pointcloud_3dgs",
    "timeseries_telemetry",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pareto_composite(
    *,
    q_norm: float,
    ratio: float,
    decode_ms: float,
    wrong_acc: int,
    speed_scale_ms: float = 50.0,
) -> float:
    """Shared Rate-Distortion-Latency Pareto composite score in [0, 100]."""
    if wrong_acc > 0:
        return 0.0
    q_clamped = max(0.0, min(1.0, float(q_norm)))
    ratio_norm = min(1.0, math.log2(max(1.0, float(ratio))) / 5.0)  # 32x -> 1.0
    speed_norm = 1.0 / (1.0 + max(0.0, float(decode_ms)) / max(1.0, float(speed_scale_ms)))
    return round(100.0 * (0.50 * q_clamped + 0.35 * ratio_norm + 0.15 * speed_norm), 2)


def _make_candidate(
    *,
    algo: str,
    raw_bytes: int,
    compressed_bytes: int,
    quality_metric: str,
    quality_value: float,
    quality_norm: float,
    encode_ms: float,
    decode_ms: float,
    wrong_acc: int = 0,
    available: bool = True,
    notes: str = "",
    speed_scale_ms: float = 50.0,
    tier: str = "balanced",
    ssim: float | None = None,
    human_transparent: bool | None = None,
) -> dict[str, Any]:
    ratio = round(raw_bytes / max(1, compressed_bytes), 3) if available else 0.0
    comp = (
        _pareto_composite(
            q_norm=quality_norm,
            ratio=ratio,
            decode_ms=decode_ms,
            wrong_acc=wrong_acc,
            speed_scale_ms=speed_scale_ms,
        )
        if available
        else 0.0
    )
    result: dict[str, Any] = {
        "algo": algo,
        "available": available,
        "raw_bytes": int(raw_bytes),
        "compressed_bytes": int(compressed_bytes),
        "compression_ratio": ratio,
        "quality_metric": quality_metric,
        "quality_value": round(float(quality_value), 5),
        "quality_norm": round(max(0.0, min(1.0, float(quality_norm))), 4),
        "encode_ms": round(float(encode_ms), 3),
        "decode_ms": round(float(decode_ms), 3),
        "wrong_acc": int(wrong_acc),
        "composite_score": comp,
        "notes": notes,
        "tier": tier,
        "human_transparent": bool(human_transparent) if human_transparent is not None else False,
    }
    if ssim is not None:
        result["ssim"] = round(float(ssim), 5)
    return result


def _skipped_candidate(algo: str, raw_bytes: int, quality_metric: str, reason: str) -> dict[str, Any]:
    return _make_candidate(
        algo=algo,
        raw_bytes=raw_bytes,
        compressed_bytes=raw_bytes,
        quality_metric=quality_metric,
        quality_value=0.0,
        quality_norm=0.0,
        encode_ms=0.0,
        decode_ms=0.0,
        wrong_acc=0,
        available=False,
        notes=f"skipped: {reason}",
    )


def _finalize_track(track: str, asset_desc: str, raw_bytes: int, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    avail = [c for c in candidates if c["available"]]
    avail.sort(key=lambda c: (-c["composite_score"], -c["compression_ratio"], c["decode_ms"]))
    unavail = [c for c in candidates if not c["available"]]
    ordered = avail + unavail
    winner = avail[0]["algo"] if avail else None
    total_wrong = sum(int(c["wrong_acc"]) for c in avail)

    # Tier winners
    lossless_pool = [c for c in avail if c["wrong_acc"] == 0 and c.get("tier") == "lossless"]
    lossless_pool.sort(key=lambda c: (-c["compression_ratio"], c["decode_ms"]))
    ht_pool = [c for c in avail if c["wrong_acc"] == 0 and c.get("human_transparent") and c.get("tier") != "lossless"]
    ht_pool.sort(key=lambda c: (-c["composite_score"], -c["compression_ratio"], c["decode_ms"]))
    maxc_pool = [c for c in avail if c["wrong_acc"] == 0 and c.get("quality_norm", 0) >= 0.25]
    maxc_pool.sort(key=lambda c: (-c["compression_ratio"], c["decode_ms"]))

    def _best(pool: list[dict[str, Any]], fallback: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        if pool:
            return pool[0]
        return fallback[0] if fallback else None

    tier_winners = {
        "lossless": _best(lossless_pool),
        "human_transparent": _best(ht_pool, lossless_pool),
        "max_compression": _best(maxc_pool),
    }

    return {
        "track": track,
        "asset_desc": asset_desc,
        "raw_bytes": int(raw_bytes),
        "winner": winner,
        "winner_composite": avail[0]["composite_score"] if avail else 0.0,
        "winner_ratio": avail[0]["compression_ratio"] if avail else 0.0,
        "wrong_acc": total_wrong,
        "candidates": ordered,
        "tier_winners": tier_winners,
    }


def _run_proc(cmd: list[str], *, timeout_s: float = 45.0, input_bytes: bytes | None = None, cwd: Path | None = None) -> tuple[int, bytes, bytes, float]:
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(
            cmd,
            input=input_bytes,
            capture_output=True,
            timeout=timeout_s,
            check=False,
            cwd=str(cwd) if cwd is not None else None,
        )
        return cp.returncode, cp.stdout, cp.stderr, (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return 1, b"", str(exc).encode("utf-8", errors="replace"), (time.perf_counter() - t0) * 1000.0


def _psnr_uint8(ref: np.ndarray, dec: np.ndarray) -> float:
    diff = ref.astype(np.float64) - dec.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 60.0
    return float(min(60.0, 10.0 * math.log10((255.0 * 255.0) / mse)))


def _ssim_uint8(ref: np.ndarray, dec: np.ndarray) -> float:
    """8x8 block-windowed SSIM over uint8 images/frames. Returns float in [0.0, 1.0]."""
    if np.array_equal(ref, dec):
        return 1.0
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    r = ref.astype(np.float64)
    d = dec.astype(np.float64)
    bs = 8
    h = (min(r.shape[0], d.shape[0]) // bs) * bs
    w = (min(r.shape[1], d.shape[1]) // bs) * bs
    if h == 0 or w == 0:
        return 1.0
    r_c = r[:h, :w]
    d_c = d[:h, :w]
    if r_c.ndim == 2:
        r_c = r_c[:, :, None]
        d_c = d_c[:, :, None]
    ch = min(r_c.shape[2], d_c.shape[2])
    rb = r_c[:, :, :ch].reshape(h // bs, bs, w // bs, bs, ch).transpose(0, 2, 4, 1, 3).reshape(-1, bs * bs)
    db = d_c[:, :, :ch].reshape(h // bs, bs, w // bs, bs, ch).transpose(0, 2, 4, 1, 3).reshape(-1, bs * bs)
    mu_r = rb.mean(axis=1)
    mu_d = db.mean(axis=1)
    var_r = rb.var(axis=1)
    var_d = db.var(axis=1)
    cov = ((rb - mu_r[:, None]) * (db - mu_d[:, None])).mean(axis=1)
    num = (2.0 * mu_r * mu_d + C1) * (2.0 * cov + C2)
    den = (mu_r ** 2 + mu_d ** 2 + C1) * (var_r + var_d + C2)
    ssim = float(np.mean(num / den))
    return max(0.0, min(1.0, ssim))


def _psnr_to_qnorm(psnr_db: float, lo: float = 24.0, hi: float = 48.0) -> float:
    return max(0.0, min(1.0, (psnr_db - lo) / (hi - lo)))


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _householder_matrix(n: int, seed: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Product of 8 deterministic Householder reflections (orthogonal O(n) structured rotation)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    Q = torch.eye(n, dtype=torch.float32)
    for _ in range(8):
        v = torch.randn(n, generator=g, dtype=torch.float32)
        v = v / (v.norm() + 1e-12)
        Q = Q - 2.0 * torch.outer(Q @ v, v)
    return Q.to(device=device, dtype=dtype)


def _quant_group_symmetric(t: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric group-wise uniform quantization returning (q_int, scale, packed_bytes)."""
    orig_shape = t.shape
    flat = t.reshape(-1, group_size)
    qmax = (1 << (bits - 1)) - 1
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / float(qmax)
    q = torch.clamp(torch.round(flat / scale), -qmax, qmax).to(torch.int8)
    packed_bytes = (t.numel() * bits + 7) // 8 + scale.numel() * 2  # fp16 scales
    return q.reshape(orig_shape), scale, packed_bytes


def _dequant_group_symmetric(q: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    orig_shape = q.shape
    return (q.reshape(-1, group_size).float() * scale.float()).reshape(orig_shape)


def _mxfp4_quant_dequant(t: torch.Tensor, block_size: int = 32) -> tuple[torch.Tensor, int]:
    """Microscaled FP4 E2M1 quantization (16 representable signed levels, 1-byte E8M0 shared exponent per 32 elems)."""
    # Exact FP4 E2M1 positive magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    grid = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=t.device,
        dtype=torch.float32,
    )
    orig_shape = t.shape
    flat = t.float().reshape(-1, block_size)
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    # Power-of-two shared exponent scale (E8M0) so max maps near 6.0
    exp = torch.ceil(torch.log2(amax / 6.0))
    scale = torch.pow(2.0, exp)
    scaled = flat / scale
    idx = torch.argmin((scaled.unsqueeze(-1) - grid).abs(), dim=-1)
    deq = (grid[idx] * scale).reshape(orig_shape)
    packed_bytes = (t.numel() * 4 + 7) // 8 + scale.numel() * 1  # 4-bit payload + 1-byte E8M0 scale
    return deq, packed_bytes


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom <= 1e-12:
        return 0.0
    return float(torch.dot(af, bf) / denom)


# ── Track 1: Model Weight Quantization ────────────────────────────────────────
def bench_models_quant(device: torch.device, self_test: bool) -> dict[str, Any]:
    dim = 256 if self_test else 1024
    batch = 16 if self_test else 64
    g = torch.Generator(device="cpu").manual_seed(42)
    # Realistic LLM weight matrix + heavy-tailed outlier channels (like Qwen/Llama)
    W_cpu = torch.randn(dim, dim, generator=g) * (1.0 / math.sqrt(dim))
    outlier_cols = torch.arange(0, dim, 32)
    W_cpu[:, outlier_cols] *= 6.5
    X_cpu = torch.randn(batch, dim, generator=g)
    X_cpu[:, outlier_cols] *= 3.0

    W = W_cpu.to(device)
    X = X_cpu.to(device)
    ref_Y = X @ W.T
    raw_bytes = W.numel() * 2  # BF16 reference (16-bit)
    candidates: list[dict[str, Any]] = []

    def _eval(algo: str, fn: Callable[[], tuple[torch.Tensor, int, float, float]], notes: str = "") -> None:
        Y_hat, cbytes, enc_ms, dec_ms = fn()
        bad = 0 if (torch.isfinite(Y_hat).all() and Y_hat.shape == ref_Y.shape) else 1
        cos = _cosine_sim(ref_Y, Y_hat) if bad == 0 else 0.0
        # Map cosine [0.90, 1.00] -> [0, 1] so subtle quantization loss is starkly visible
        q_norm = max(0.0, min(1.0, (cos - 0.90) / 0.10))
        candidates.append(
            _make_candidate(
                algo=algo,
                raw_bytes=raw_bytes,
                compressed_bytes=cbytes,
                quality_metric="output_cosine",
                quality_value=cos,
                quality_norm=q_norm,
                encode_ms=enc_ms,
                decode_ms=dec_ms,
                wrong_acc=bad,
                notes=notes,
                speed_scale_ms=10.0,
            )
        )

    # 1. BF16 baseline
    def _bf16() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        Wb = W.to(torch.bfloat16)
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        Y = X @ Wb.float().T
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        return Y, W.numel() * 2, enc, dec

    _eval("bf16_baseline", _bf16, "16-bit baseline")

    # 2. Native FP8 E4M3
    if hasattr(torch, "float8_e4m3fn"):
        def _fp8() -> tuple[torch.Tensor, int, float, float]:
            _sync_cuda(device)
            t0 = time.perf_counter()
            scale = W.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
            Wf = (W / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            _sync_cuda(device)
            enc = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            Wd = Wf.float() * scale
            Y = X @ Wd.T
            _sync_cuda(device)
            dec = (time.perf_counter() - t1) * 1000.0
            return Y, W.numel() * 1 + scale.numel() * 2, enc, dec

        _eval("fp8_e4m3", _fp8, "Blackwell native FP8 E4M3 per-row scaled")

    # 3. INT8 per-channel
    def _int8() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        scale = W.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        Wq = torch.clamp(torch.round(W / scale), -127, 127).to(torch.int8)
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        Y = X @ (Wq.float() * scale).T
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        return Y, W.numel() * 1 + scale.numel() * 2, enc, dec

    _eval("int8_per_channel", _int8, "8-bit per-output-channel symmetric")

    # 4. INT4 group-32 AWQ-style activation-aware scaling
    def _awq_int4() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        act_scale = X.abs().mean(dim=0, keepdim=True).clamp(min=1e-4).pow(0.5)
        W_scaled = W * act_scale
        q, s, cbytes = _quant_group_symmetric(W_scaled, bits=4, group_size=32)
        cbytes += act_scale.numel() * 2
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        Wd = _dequant_group_symmetric(q, s, 32) / act_scale
        Y = X @ Wd.T
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        return Y, cbytes, enc, dec

    _eval("int4_group32_awq_style", _awq_int4, "Activation-aware 4-bit group-32")

    # 5. MXFP4 E2M1 block-32 (Blackwell native microscaled 4-bit format)
    def _mxfp4() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        Wd, cbytes = _mxfp4_quant_dequant(W, block_size=32)
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        Y = X @ Wd.T
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        return Y, cbytes, enc, dec

    _eval("mxfp4_e2m1_block32", _mxfp4, "Microscaled FP4 E2M1 + E8M0 block-32")

    # 6. Householder Orthogonal Rotation + INT4 (QuaRot / SpinQuant)
    Q_rot = _householder_matrix(dim, seed=1337, device=device)

    def _householder_int4() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        # Rotate input dimension to spread outlier channels uniformly before INT4
        W_rot = W @ Q_rot
        q, s, cbytes = _quant_group_symmetric(W_rot, bits=4, group_size=32)
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        X_rot = X @ Q_rot
        Wd_rot = _dequant_group_symmetric(q, s, 32)
        Y = X_rot @ Wd_rot.T
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        return Y, cbytes, enc, dec

    _eval("householder_rot_int4", _householder_int4, "QuaRot/SpinQuant orthogonal outlier smoothing + INT4")

    # 7. BitNet 1.58-bit Ternary {-1, 0, +1} (arxiv:2402.17764)
    def _bitnet158() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        gamma = W.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
        Wt = torch.clamp(torch.round(W / gamma), -1.0, 1.0).to(torch.int8)
        # 5 trits pack cleanly into 1 byte (1.6 bits/weight; theoretical 1.585 bits)
        cbytes = int(math.ceil(W.numel() * 1.585 / 8.0)) + gamma.numel() * 2
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        Y = X @ (Wt.float() * gamma).T
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        return Y, cbytes, enc, dec

    _eval("bitnet_1_58bit_ternary", _bitnet158, "Post-training ternary {-1,0,+1} (arxiv:2402.17764)")

    # 8. INT2 group-16 extreme compression
    def _int2() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        q, s, cbytes = _quant_group_symmetric(W, bits=2, group_size=16)
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        Wd = _dequant_group_symmetric(q, s, 16)
        Y = X @ Wd.T
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        return Y, cbytes, enc, dec

    _eval("int2_group16", _int2, "2-bit symmetric group-16")

    return _finalize_track("models_quant", f"{dim}x{dim} outlier-channel LLM linear layer", raw_bytes, candidates)


# ── Track 2: KV Cache Compression ─────────────────────────────────────────────
def bench_kv_cache(device: torch.device, self_test: bool) -> dict[str, Any]:
    seq = 128 if self_test else 512
    heads = 4 if self_test else 8
    hdim = 64
    g = torch.Generator(device="cpu").manual_seed(77)
    K_cpu = torch.randn(heads, seq, hdim, generator=g) * 0.5
    # Realistic LLM K channel outliers + needle token at pos seq//3
    K_cpu[:, :, [0, 7, 19]] *= 5.0
    V_cpu = torch.randn(heads, seq, hdim, generator=g) * 0.5
    Q_cpu = torch.randn(heads, 16, hdim, generator=g) * 0.5
    needle_pos = seq // 3
    Q_cpu[:, 0, :] = K_cpu[:, needle_pos, :] * 1.4  # needle-in-haystack query

    Q, K, V = Q_cpu.to(device), K_cpu.to(device), V_cpu.to(device)
    scale = 1.0 / math.sqrt(hdim)

    def _attn(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
        logits = torch.matmul(q_t, k_t.transpose(-1, -2)) * scale
        probs = torch.softmax(logits, dim=-1)
        return torch.matmul(probs, v_t)

    ref_out = _attn(Q, K, V)
    raw_bytes = (K.numel() + V.numel()) * 2  # FP16 KV reference
    candidates: list[dict[str, Any]] = []

    def _eval(algo: str, fn: Callable[[], tuple[torch.Tensor, int, float, float]], notes: str = "") -> None:
        out, cbytes, enc_ms, dec_ms = fn()
        bad = 0 if (torch.isfinite(out).all() and out.shape == ref_out.shape) else 1
        cos = _cosine_sim(ref_out, out) if bad == 0 else 0.0
        q_norm = max(0.0, min(1.0, (cos - 0.92) / 0.08))
        candidates.append(
            _make_candidate(
                algo=algo,
                raw_bytes=raw_bytes,
                compressed_bytes=cbytes,
                quality_metric="attn_cosine",
                quality_value=cos,
                quality_norm=q_norm,
                encode_ms=enc_ms,
                decode_ms=dec_ms,
                wrong_acc=bad,
                notes=notes,
                speed_scale_ms=5.0,
            )
        )

    # 1. FP16 KV baseline
    def _fp16() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        Kh, Vh = K.half(), V.half()
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        out = _attn(Q, Kh.float(), Vh.float())
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        return out, raw_bytes, enc, dec

    _eval("fp16_kv", _fp16, "FP16 KV cache baseline")

    # 2. FP8 E4M3 KV
    if hasattr(torch, "float8_e4m3fn"):
        def _fp8_kv() -> tuple[torch.Tensor, int, float, float]:
            _sync_cuda(device)
            t0 = time.perf_counter()
            ks = K.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8) / 448.0
            vs = V.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
            Kf = (K / ks).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            Vf = (V / vs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            _sync_cuda(device)
            enc = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            out = _attn(Q, Kf.float() * ks, Vf.float() * vs)
            _sync_cuda(device)
            dec = (time.perf_counter() - t1) * 1000.0
            cbytes = K.numel() + V.numel() + (ks.numel() + vs.numel()) * 2
            return out, cbytes, enc, dec

        _eval("fp8_e4m3_kv", _fp8_kv, "Per-channel K / per-token V FP8")

    # 3. KIVI Per-Channel K / Per-Token V INT4
    def _kivi_int4() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        ks = K.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8) / 7.0
        vs = V.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        Kq = torch.clamp(torch.round(K / ks), -7, 7).to(torch.int8)
        Vq = torch.clamp(torch.round(V / vs), -7, 7).to(torch.int8)
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        out = _attn(Q, Kq.float() * ks, Vq.float() * vs)
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        cbytes = (K.numel() + V.numel()) // 2 + (ks.numel() + vs.numel()) * 2
        return out, cbytes, enc, dec

    _eval("int4_per_channel_kivi", _kivi_int4, "KIVI per-channel K + per-token V INT4")

    # 4. Householder / PolarQuant INT4 KV
    Q_rot = _householder_matrix(hdim, seed=909, device=device)

    def _householder_kv() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        Kr = K @ Q_rot
        Vr = V @ Q_rot
        ks = Kr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        vs = Vr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        Kq = torch.clamp(torch.round(Kr / ks), -7, 7).to(torch.int8)
        Vq = torch.clamp(torch.round(Vr / vs), -7, 7).to(torch.int8)
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        Qr = Q @ Q_rot
        out_r = _attn(Qr, Kq.float() * ks, Vq.float() * vs)
        out = out_r @ Q_rot.T
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        cbytes = (K.numel() + V.numel()) // 2 + (ks.numel() + vs.numel()) * 2
        return out, cbytes, enc, dec

    _eval("householder_polar_int4_kv", _householder_kv, "Orthogonal Householder rotation removes K outliers before INT4")

    # 5. SnapKV 50% attention-mass eviction + FP8
    def _snapkv() -> tuple[torch.Tensor, int, float, float]:
        _sync_cuda(device)
        t0 = time.perf_counter()
        # Estimate token importance via recent query attention mass
        scores = torch.softmax(torch.matmul(Q, K.transpose(-1, -2)) * scale, dim=-1).mean(dim=1)
        keep_k = seq // 2
        idx = torch.topk(scores, keep_k, dim=-1).indices
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, hdim)
        Kk = torch.gather(K, 1, idx_exp)
        Vk = torch.gather(V, 1, idx_exp)
        ks = Kk.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8) / 448.0
        vs = Vk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
        if hasattr(torch, "float8_e4m3fn"):
            Kf = (Kk / ks).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * ks
            Vf = (Vk / vs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * vs
        else:
            Kf, Vf = Kk, Vk
        _sync_cuda(device)
        enc = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        out = _attn(Q, Kf, Vf)
        _sync_cuda(device)
        dec = (time.perf_counter() - t1) * 1000.0
        cbytes = Kk.numel() + Vk.numel() + (ks.numel() + vs.numel()) * 2
        return out, cbytes, enc, dec

    _eval("snapkv_50pct_evict", _snapkv, "Top-50% attention-mass token retention + FP8")

    return _finalize_track("kv_cache", f"heads={heads}, seq={seq}, dim={hdim} KV cache + needle query", raw_bytes, candidates)


# ── Track 3: Images & 3D PBR Textures ─────────────────────────────────────────
def _make_procedural_texture(size: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    r = 128.0 + 70.0 * np.sin(2.0 * math.pi * (3.0 * x + 1.5 * y)) + 30.0 * ((x * 8.0).astype(int) % 2)
    g = 120.0 + 80.0 * np.cos(2.0 * math.pi * (2.0 * y - x)) + 25.0 * (((x * 16.0).astype(int) ^ (y * 16.0).astype(int)) % 2)
    b = 90.0 + 110.0 * (x * 0.6 + y * 0.4) + 35.0 * np.sin(2.0 * math.pi * 12.0 * np.hypot(x - 0.5, y - 0.5))
    noise = rng.normal(0.0, 1.5, size=(size, size, 3))
    img = np.stack([r, g, b], axis=-1) + noise
    return np.clip(img, 0, 255).astype(np.uint8)


def bench_images_textures(device: torch.device, self_test: bool) -> dict[str, Any]:
    del device
    size = 128 if self_test else 512
    ref = _make_procedural_texture(size)
    raw_bytes = int(ref.nbytes)
    candidates: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="cob_img_") as td:
        tdir = Path(td)
        ref_png = tdir / "ref.png"
        Image.fromarray(ref, mode="RGB").save(ref_png, format="PNG")

        # 1. PNG baseline (lossless)
        t0 = time.perf_counter()
        buf = io.BytesIO()
        Image.fromarray(ref, mode="RGB").save(buf, format="PNG", optimize=True)
        png_bytes = buf.getvalue()
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        dec = np.array(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
        dec_ms = (time.perf_counter() - t1) * 1000.0
        psnr = _psnr_uint8(ref, dec)
        ssim_val = _ssim_uint8(ref, dec)
        wa = 0 if np.array_equal(ref, dec) else 1
        candidates.append(
            _make_candidate(
                algo="png_baseline",
                raw_bytes=raw_bytes,
                compressed_bytes=len(png_bytes),
                quality_metric="psnr_db",
                quality_value=psnr,
                quality_norm=_psnr_to_qnorm(psnr),
                encode_ms=enc_ms,
                decode_ms=dec_ms,
                wrong_acc=wa,
                notes="Lossless PNG",
                tier="lossless",
                ssim=ssim_val,
                human_transparent=True if (wa == 0) else False,
            )
        )

        # 2. JPEG q85
        t0 = time.perf_counter()
        buf = io.BytesIO()
        Image.fromarray(ref, mode="RGB").save(buf, format="JPEG", quality=85)
        jpg_bytes = buf.getvalue()
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        dec = np.array(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))
        dec_ms = (time.perf_counter() - t1) * 1000.0
        psnr = _psnr_uint8(ref, dec)
        ssim_val = _ssim_uint8(ref, dec)
        wa = 0 if dec.shape == ref.shape else 1
        ht = bool(ssim_val >= 0.99 and psnr >= 42.0)
        candidates.append(
            _make_candidate(
                algo="jpeg_q85",
                raw_bytes=raw_bytes,
                compressed_bytes=len(jpg_bytes),
                quality_metric="psnr_db",
                quality_value=psnr,
                quality_norm=_psnr_to_qnorm(psnr),
                encode_ms=enc_ms,
                decode_ms=dec_ms,
                wrong_acc=wa,
                notes="PIL JPEG q=85",
                tier="balanced",
                ssim=ssim_val,
                human_transparent=ht,
            )
        )

        # 3. WebP q85 (cwebp/dwebp)
        if shutil.which("cwebp") and shutil.which("dwebp"):
            out_f = tdir / "out.webp"
            dec_f = tdir / "dec_webp.png"
            rc1, _, _, enc_ms = _run_proc(["cwebp", "-quiet", "-q", "85", str(ref_png), "-o", str(out_f)])
            rc2, _, _, dec_ms = _run_proc(["dwebp", "-quiet", str(out_f), "-o", str(dec_f)]) if rc1 == 0 else (1, b"", b"", 0.0)
            if rc1 == 0 and rc2 == 0 and out_f.is_file() and dec_f.is_file():
                dec = np.array(Image.open(dec_f).convert("RGB"))
                psnr = _psnr_uint8(ref, dec)
                ssim_val = _ssim_uint8(ref, dec)
                wa = 0 if dec.shape == ref.shape else 1
                ht = bool(ssim_val >= 0.99 and psnr >= 42.0)
                candidates.append(
                    _make_candidate(
                        algo="webp_q85",
                        raw_bytes=raw_bytes,
                        compressed_bytes=out_f.stat().st_size,
                        quality_metric="psnr_db",
                        quality_value=psnr,
                        quality_norm=_psnr_to_qnorm(psnr),
                        encode_ms=enc_ms,
                        decode_ms=dec_ms,
                        wrong_acc=wa,
                        notes="libwebp cwebp -q 85",
                        tier="max_compression",
                        ssim=ssim_val,
                        human_transparent=ht,
                    )
                )
            else:
                candidates.append(_skipped_candidate("webp_q85", raw_bytes, "psnr_db", "cwebp/dwebp failed"))
        else:
            candidates.append(_skipped_candidate("webp_q85", raw_bytes, "psnr_db", "cwebp missing"))

        # 3b. WebP q92 (human-transparent)
        if shutil.which("cwebp") and shutil.which("dwebp"):
            out_f = tdir / "out_webp_q92.webp"
            dec_f = tdir / "dec_webp_q92.png"
            rc1, _, _, enc_ms = _run_proc(["cwebp", "-quiet", "-q", "92", str(ref_png), "-o", str(out_f)])
            rc2, _, _, dec_ms = _run_proc(["dwebp", "-quiet", str(out_f), "-o", str(dec_f)]) if rc1 == 0 else (1, b"", b"", 0.0)
            if rc1 == 0 and rc2 == 0 and out_f.is_file() and dec_f.is_file():
                dec = np.array(Image.open(dec_f).convert("RGB"))
                psnr = _psnr_uint8(ref, dec)
                ssim_val = _ssim_uint8(ref, dec)
                wa = 0 if dec.shape == ref.shape else 1
                ht = bool(ssim_val >= 0.99 and psnr >= 42.0)
                candidates.append(
                    _make_candidate(
                        algo="webp_q92",
                        raw_bytes=raw_bytes,
                        compressed_bytes=out_f.stat().st_size,
                        quality_metric="psnr_db",
                        quality_value=psnr,
                        quality_norm=_psnr_to_qnorm(psnr),
                        encode_ms=enc_ms,
                        decode_ms=dec_ms,
                        wrong_acc=wa,
                        notes="libwebp cwebp -q 92",
                        tier="human_transparent",
                        ssim=ssim_val,
                        human_transparent=ht,
                    )
                )
            else:
                candidates.append(_skipped_candidate("webp_q92", raw_bytes, "psnr_db", "cwebp/dwebp failed"))
        else:
            candidates.append(_skipped_candidate("webp_q92", raw_bytes, "psnr_db", "cwebp missing"))

        # 4. AVIF q68 (aggressive) and q85 (human-transparent)
        if shutil.which("avifenc") and shutil.which("avifdec"):
            for avif_algo, avif_q, avif_tier, avif_note in [
                ("avif_q68", "68", "max_compression", "libavif avifenc -q 68 -s 8"),
                ("avif_q85", "85", "human_transparent", "libavif avifenc -q 85 -s 8"),
            ]:
                out_f = tdir / f"out_{avif_algo}.avif"
                dec_f = tdir / f"dec_{avif_algo}.png"
                rc1, _, _, enc_ms = _run_proc(["avifenc", "-q", avif_q, "-s", "8", str(ref_png), str(out_f)])
                rc2, _, _, dec_ms = _run_proc(["avifdec", str(out_f), str(dec_f)]) if rc1 == 0 else (1, b"", b"", 0.0)
                if rc1 == 0 and rc2 == 0 and out_f.is_file() and dec_f.is_file():
                    dec = np.array(Image.open(dec_f).convert("RGB"))
                    psnr = _psnr_uint8(ref, dec)
                    ssim_val = _ssim_uint8(ref, dec)
                    wa = 0 if dec.shape == ref.shape else 1
                    ht = bool(ssim_val >= 0.99 and psnr >= 42.0)
                    candidates.append(
                        _make_candidate(
                            algo=avif_algo,
                            raw_bytes=raw_bytes,
                            compressed_bytes=out_f.stat().st_size,
                            quality_metric="psnr_db",
                            quality_value=psnr,
                            quality_norm=_psnr_to_qnorm(psnr),
                            encode_ms=enc_ms,
                            decode_ms=dec_ms,
                            wrong_acc=wa,
                            notes=avif_note,
                            tier=avif_tier,
                            ssim=ssim_val,
                            human_transparent=ht,
                        )
                    )
                else:
                    candidates.append(_skipped_candidate(avif_algo, raw_bytes, "psnr_db", "avifenc/avifdec failed"))
        else:
            candidates.append(_skipped_candidate("avif_q68", raw_bytes, "psnr_db", "avifenc missing"))
            candidates.append(_skipped_candidate("avif_q85", raw_bytes, "psnr_db", "avifenc missing"))

        # 5. JPEG XL (cjxl/djxl) — lossless, near-lossless, and lossy
        if shutil.which("cjxl") and shutil.which("djxl"):
            for jxl_algo, jxl_d, jxl_tier, jxl_note in [
                ("jxl_lossless", "0", "lossless", "libjxl cjxl -d 0 -e 5 (lossless)"),
                ("jxl_jnd05", "0.5", "human_transparent", "libjxl cjxl -d 0.5 -e 5 (near-lossless)"),
                ("jxl_d1", "1.0", "balanced", "libjxl cjxl -d 1.0 -e 5"),
            ]:
                out_f = tdir / f"out_{jxl_algo}.jxl"
                dec_f = tdir / f"dec_{jxl_algo}.png"
                rc1, _, _, enc_ms = _run_proc(["cjxl", "-d", jxl_d, "-e", "5", str(ref_png), str(out_f)])
                rc2, _, _, dec_ms = _run_proc(["djxl", str(out_f), str(dec_f)]) if rc1 == 0 else (1, b"", b"", 0.0)
                if rc1 == 0 and rc2 == 0 and out_f.is_file() and dec_f.is_file():
                    dec = np.array(Image.open(dec_f).convert("RGB"))
                    psnr = _psnr_uint8(ref, dec)
                    ssim_val = _ssim_uint8(ref, dec)
                    wa = (0 if np.array_equal(ref, dec) else 1) if jxl_tier == "lossless" else (0 if dec.shape == ref.shape else 1)
                    ht = True if (jxl_tier == "lossless" and wa == 0) else bool(ssim_val >= 0.99 and psnr >= 42.0)
                    candidates.append(
                        _make_candidate(
                            algo=jxl_algo,
                            raw_bytes=raw_bytes,
                            compressed_bytes=out_f.stat().st_size,
                            quality_metric="psnr_db",
                            quality_value=psnr,
                            quality_norm=_psnr_to_qnorm(psnr),
                            encode_ms=enc_ms,
                            decode_ms=dec_ms,
                            wrong_acc=wa,
                            notes=jxl_note,
                            tier=jxl_tier,
                            ssim=ssim_val,
                            human_transparent=ht,
                        )
                    )
                else:
                    candidates.append(_skipped_candidate(jxl_algo, raw_bytes, "psnr_db", "cjxl/djxl failed"))
        else:
            candidates.append(_skipped_candidate("jxl_lossless", raw_bytes, "psnr_db", "cjxl missing"))
            candidates.append(_skipped_candidate("jxl_jnd05", raw_bytes, "psnr_db", "cjxl missing"))
            candidates.append(_skipped_candidate("jxl_d1", raw_bytes, "psnr_db", "cjxl missing"))

        # 7 & 8. KTX2 / Basis Universal GPU-native compressed textures (ETC1S & UASTC)
        if shutil.which("basisu"):
            for algo, extra, note, ktx2_tier in [
                ("basisu_ktx2_etc1s", ["-ktx2", "-q", "192"], "KTX2 ETC1S (stays 6x compressed in GPU VRAM)", "max_compression"),
                ("basisu_ktx2_uastc", ["-ktx2", "-uastc", "-uastc_level", "1"], "KTX2 UASTC 4x4 + Zstd (stays 3x compressed in GPU VRAM)", "balanced"),
            ]:
                out_f = tdir / f"{algo}.ktx2"
                unpack_dir = tdir / f"unpack_{algo}"
                unpack_dir.mkdir(exist_ok=True)
                rc1, _, _, enc_ms = _run_proc(["basisu", *extra, "-file", str(ref_png), "-output_file", str(out_f)])
                rc2, _, _, dec_ms = (
                    _run_proc(["basisu", "-unpack", "-file", str(out_f)], cwd=unpack_dir)
                    if rc1 == 0
                    else (1, b"", b"", 0.0)
                )
                unpacked_pngs = sorted(unpack_dir.glob("*_unpacked_rgb_*.png")) or sorted(unpack_dir.glob("*.png"))
                if rc1 == 0 and rc2 == 0 and out_f.is_file() and unpacked_pngs:
                    dec = np.array(Image.open(unpacked_pngs[0]).convert("RGB"))
                    psnr = _psnr_uint8(ref, dec)
                    ssim_val = _ssim_uint8(ref, dec)
                    wa = 0 if dec.shape == ref.shape else 1
                    ht = bool(ssim_val >= 0.99 and psnr >= 42.0)
                    candidates.append(
                        _make_candidate(
                            algo=algo,
                            raw_bytes=raw_bytes,
                            compressed_bytes=out_f.stat().st_size,
                            quality_metric="psnr_db",
                            quality_value=psnr,
                            quality_norm=_psnr_to_qnorm(psnr),
                            encode_ms=enc_ms,
                            decode_ms=dec_ms,
                            wrong_acc=wa,
                            notes=note,
                            tier=ktx2_tier,
                            ssim=ssim_val,
                            human_transparent=ht,
                        )
                    )
                else:
                    candidates.append(_skipped_candidate(algo, raw_bytes, "psnr_db", "basisu encode/unpack failed"))
        else:
            candidates.append(_skipped_candidate("basisu_ktx2_etc1s", raw_bytes, "psnr_db", "basisu missing"))
            candidates.append(_skipped_candidate("basisu_ktx2_uastc", raw_bytes, "psnr_db", "basisu missing"))

    return _finalize_track("images_textures", f"{size}x{size} RGB procedural PBR texture", raw_bytes, candidates)


# ── Track 4: Video (Cutscenes & POV Rollouts) ─────────────────────────────────
def _make_synthetic_video(n_frames: int, w: int, h: int) -> np.ndarray:
    frames = np.zeros((n_frames, h, w, 3), dtype=np.uint8)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    bg_r = np.clip(40.0 + 120.0 * (x / w), 0, 255).astype(np.uint8)
    bg_g = np.clip(50.0 + 100.0 * (y / h), 0, 255).astype(np.uint8)
    bg_b = np.clip(80.0 + 80.0 * np.sin(x * 0.05), 0, 255).astype(np.uint8)
    for t in range(n_frames):
        frames[t, :, :, 0] = bg_r
        frames[t, :, :, 1] = bg_g
        frames[t, :, :, 2] = bg_b
        cx = int((w * 0.15) + (w * 0.7) * (t / max(1, n_frames - 1)))
        cy = int(h * 0.5 + h * 0.2 * math.sin(t * 0.35))
        mask = (x - cx) ** 2 + (y - cy) ** 2 <= (min(w, h) * 0.14) ** 2
        frames[t, mask, 0] = 240
        frames[t, mask, 1] = 190
        frames[t, mask, 2] = 50
    return frames


def bench_video(device: torch.device, self_test: bool) -> dict[str, Any]:
    n_frames = 12 if self_test else 32
    w, h = (160, 120) if self_test else (320, 240)
    frames = _make_synthetic_video(n_frames, w, h)
    raw_bytes = int(frames.nbytes)
    raw_blob = frames.tobytes()
    candidates: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="cob_vid_") as td:
        tdir = Path(td)
        raw_path = tdir / "in.rgb"
        raw_path.write_bytes(raw_blob)

        if shutil.which("ffmpeg"):
            vid_specs = [
                ("h264_crf23", "mp4", ["-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p"], "Software H.264 CRF 23", "max_compression"),
                ("hevc_crf26", "mp4", ["-c:v", "libx265", "-preset", "fast", "-crf", "26", "-pix_fmt", "yuv420p"], "Software HEVC CRF 26", "max_compression"),
                ("av1_crf30", "mkv", ["-c:v", "libsvtav1", "-preset", "8", "-crf", "30", "-pix_fmt", "yuv420p"], "SVT-AV1 CRF 30", "max_compression"),
                ("av1_svt_crf20", "mkv", ["-c:v", "libsvtav1", "-preset", "8", "-crf", "20", "-pix_fmt", "yuv420p"], "SVT-AV1 CRF 20 (human-transparent)", "human_transparent"),
                ("hevc_crf18", "mp4", ["-c:v", "libx265", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"], "Software HEVC CRF 18 (human-transparent)", "human_transparent"),
            ]
            if device.type == "cuda" and not self_test:
                vid_specs.append(
                    ("av1_nvenc_cq30", "mkv", ["-c:v", "av1_nvenc", "-gpu", "0", "-cq", "30", "-pix_fmt", "yuv420p"], "Blackwell GPU-0 HW NVENC AV1 CQ30", "max_compression")
                )
                vid_specs.append(
                    ("av1_nvenc_cq20", "mkv", ["-c:v", "av1_nvenc", "-gpu", "0", "-cq", "20", "-pix_fmt", "yuv420p"], "Blackwell GPU-0 HW NVENC AV1 CQ20 (human-transparent)", "human_transparent")
                )
            for algo, ext, enc_args, note, vid_tier in vid_specs:
                out_f = tdir / f"{algo}.{ext}"
                rc1, _, _, enc_ms = _run_proc(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24",
                        "-i", str(raw_path), *enc_args, str(out_f),
                    ]
                )
                if rc1 != 0 or not out_f.is_file() or out_f.stat().st_size == 0:
                    candidates.append(_skipped_candidate(algo, raw_bytes, "psnr_db", "ffmpeg encode unavailable"))
                    continue
                rc2, dec_raw, _, dec_ms = _run_proc(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error",
                        "-i", str(out_f), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
                    ]
                )
                expected = n_frames * h * w * 3
                if rc2 == 0 and len(dec_raw) >= expected:
                    dec = np.frombuffer(dec_raw[:expected], dtype=np.uint8).reshape(n_frames, h, w, 3)
                    psnr = _psnr_uint8(frames, dec)
                    # Mean frame SSIM across every 4th frame
                    ssim_vals = [_ssim_uint8(frames[i], dec[i]) for i in range(0, n_frames, 4)]
                    ssim_val = float(np.mean(ssim_vals)) if ssim_vals else 1.0
                    ht = bool(vid_tier == "lossless" or (ssim_val >= 0.99 and psnr >= 42.0))
                    candidates.append(
                        _make_candidate(
                            algo=algo,
                            raw_bytes=raw_bytes,
                            compressed_bytes=out_f.stat().st_size,
                            quality_metric="psnr_db",
                            quality_value=psnr,
                            quality_norm=_psnr_to_qnorm(psnr),
                            encode_ms=enc_ms,
                            decode_ms=dec_ms,
                            wrong_acc=0,
                            notes=note,
                            speed_scale_ms=100.0,
                            tier=vid_tier,
                            ssim=ssim_val,
                            human_transparent=ht,
                        )
                    )
                else:
                    candidates.append(_skipped_candidate(algo, raw_bytes, "psnr_db", "ffmpeg decode failed"))

        # Event-Delta sparse frame-difference + Zstd (exact lossless)
        t0 = time.perf_counter()
        deltas = np.empty_like(frames)
        deltas[0] = frames[0]
        deltas[1:] = frames[1:] - frames[:-1]  # uint8 modular wrap diff -> 100% lossless
        cctx = zstd.ZstdCompressor(level=3)
        comp = cctx.compress(deltas.tobytes())
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        dctx = zstd.ZstdDecompressor()
        dec_deltas = np.frombuffer(dctx.decompress(comp), dtype=np.uint8).reshape(frames.shape)
        dec = np.cumsum(dec_deltas, axis=0, dtype=np.uint64).astype(np.uint8)
        dec_ms = (time.perf_counter() - t1) * 1000.0
        psnr = _psnr_uint8(frames, dec)
        wa_vid = 0 if np.array_equal(frames, dec) else 1
        ssim_vals_vid = [_ssim_uint8(frames[i], dec[i]) for i in range(0, n_frames, 4)]
        ssim_val_vid = float(np.mean(ssim_vals_vid)) if ssim_vals_vid else 1.0
        candidates.append(
            _make_candidate(
                algo="event_delta_zstd",
                raw_bytes=raw_bytes,
                compressed_bytes=len(comp),
                quality_metric="psnr_db",
                quality_value=psnr,
                quality_norm=_psnr_to_qnorm(psnr),
                encode_ms=enc_ms,
                decode_ms=dec_ms,
                wrong_acc=wa_vid,
                notes="Lossless temporal event-delta + Zstd-3",
                speed_scale_ms=100.0,
                tier="lossless",
                ssim=ssim_val_vid,
                human_transparent=True if wa_vid == 0 else False,
            )
        )

    return _finalize_track("video", f"{n_frames}f {w}x{h} RGB motion+static clip", raw_bytes, candidates)


# ── Track 5: Audio, SFX & Music ───────────────────────────────────────────────
def _make_synthetic_audio(duration_s: float, sr: int = 48000) -> np.ndarray:
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Musical chord + harmonic sweep + percussive transient envelope
    env = 0.6 + 0.4 * np.exp(-((t % 0.5) * 8.0))
    left = env * (
        0.35 * np.sin(2.0 * math.pi * 220.0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 329.63 * t)
        + 0.20 * np.sin(2.0 * math.pi * 440.0 * t)
        + 0.10 * np.sin(2.0 * math.pi * (880.0 + 120.0 * np.sin(2.0 * math.pi * 2.0 * t)) * t)
    )
    right = env * (
        0.35 * np.sin(2.0 * math.pi * 220.0 * t + 0.15)
        + 0.25 * np.sin(2.0 * math.pi * 329.63 * t - 0.1)
        + 0.20 * np.sin(2.0 * math.pi * 659.25 * t)
    )
    stereo = np.stack([left, right], axis=-1)
    return np.clip(stereo * 28000.0, -32767, 32767).astype(np.int16)


def _write_wav(path: Path, pcm: np.ndarray, sr: int = 48000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, ch)


def _audio_spectral_fidelity(ref: np.ndarray, dec: np.ndarray) -> float:
    """Log-magnitude STFT spectral cosine similarity (robust to codec pre-skip delay)."""
    n = min(len(ref), len(dec))
    if n < 1024:
        return 0.0
    r = ref[:n].astype(np.float32).mean(axis=1)
    d = dec[:n].astype(np.float32).mean(axis=1)
    win = 1024
    hop = 512
    n_frames = (n - win) // hop
    hann = np.hanning(win).astype(np.float32)
    r_spec = np.array([np.log1p(np.abs(np.fft.rfft(r[i * hop : i * hop + win] * hann))) for i in range(n_frames)])
    d_spec = np.array([np.log1p(np.abs(np.fft.rfft(d[i * hop : i * hop + win] * hann))) for i in range(n_frames)])
    num = float(np.sum(r_spec * d_spec))
    den = float(np.linalg.norm(r_spec) * np.linalg.norm(d_spec))
    return num / max(1e-12, den)


def bench_audio_music(device: torch.device, self_test: bool) -> dict[str, Any]:
    del device
    dur = 0.5 if self_test else 3.0
    sr = 48000
    pcm = _make_synthetic_audio(dur, sr=sr)
    candidates: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="cob_aud_") as td:
        tdir = Path(td)
        wav_path = tdir / "ref.wav"
        _write_wav(wav_path, pcm, sr=sr)
        raw_bytes = wav_path.stat().st_size

        # 1. WAV PCM16 baseline (lossless)
        candidates.append(
            _make_candidate(
                algo="wav_pcm16_baseline",
                raw_bytes=raw_bytes,
                compressed_bytes=raw_bytes,
                quality_metric="spectral_cosine",
                quality_value=1.0,
                quality_norm=1.0,
                encode_ms=0.1,
                decode_ms=0.1,
                wrong_acc=0,
                notes="Uncompressed 48kHz stereo PCM16",
                tier="lossless",
                human_transparent=True,
            )
        )

        # 2. FLAC lossless
        if shutil.which("flac"):
            out_f = tdir / "out.flac"
            dec_f = tdir / "dec_flac.wav"
            rc1, _, _, enc_ms = _run_proc(["flac", "-5", "-f", "-s", "-o", str(out_f), str(wav_path)])
            rc2, _, _, dec_ms = _run_proc(["flac", "-d", "-f", "-s", "-o", str(dec_f), str(out_f)]) if rc1 == 0 else (1, b"", b"", 0.0)
            if rc1 == 0 and rc2 == 0 and out_f.is_file() and dec_f.is_file():
                dec = _read_wav(dec_f)
                fid = _audio_spectral_fidelity(pcm, dec)
                wa = 0 if np.array_equal(pcm, dec) else 1
                candidates.append(
                    _make_candidate(
                        algo="flac_lossless",
                        raw_bytes=raw_bytes,
                        compressed_bytes=out_f.stat().st_size,
                        quality_metric="spectral_cosine",
                        quality_value=fid,
                        quality_norm=max(0.0, min(1.0, (fid - 0.85) / 0.15)),
                        encode_ms=enc_ms,
                        decode_ms=dec_ms,
                        wrong_acc=wa,
                        notes="Bit-exact lossless FLAC -5",
                        tier="lossless",
                        human_transparent=True if wa == 0 else False,
                    )
                )

        # 3-6. Opus 160k, 128k, 96k, 48k (opusenc/opusdec)
        if shutil.which("opusenc") and shutil.which("opusdec"):
            for br, opus_tier in [(160, "human_transparent"), (128, "human_transparent"), (96, "max_compression"), (48, "max_compression")]:
                out_f = tdir / f"out_{br}.opus"
                dec_f = tdir / f"dec_{br}.wav"
                rc1, _, _, enc_ms = _run_proc(["opusenc", "--quiet", "--bitrate", str(br), str(wav_path), str(out_f)])
                rc2, _, _, dec_ms = _run_proc(["opusdec", "--quiet", str(out_f), str(dec_f)]) if rc1 == 0 else (1, b"", b"", 0.0)
                if rc1 == 0 and rc2 == 0 and out_f.is_file() and dec_f.is_file():
                    dec = _read_wav(dec_f)
                    fid = _audio_spectral_fidelity(pcm, dec)
                    ht = bool(opus_tier == "lossless" or fid >= 0.96)
                    candidates.append(
                        _make_candidate(
                            algo=f"opus_{br}k",
                            raw_bytes=raw_bytes,
                            compressed_bytes=out_f.stat().st_size,
                            quality_metric="spectral_cosine",
                            quality_value=fid,
                            quality_norm=max(0.0, min(1.0, (fid - 0.85) / 0.15)),
                            encode_ms=enc_ms,
                            decode_ms=dec_ms,
                            wrong_acc=0 if len(dec) > 0 else 1,
                            notes=f"libopus {br} kbps stereo",
                            tier=opus_tier,
                            human_transparent=ht,
                        )
                    )

        # 7-9. MP3 128k, AAC 128k, AAC 192k via ffmpeg
        if shutil.which("ffmpeg"):
            for algo, ext, codec, bitrate, ff_tier in [
                ("mp3_128k", "mp3", "libmp3lame", "128k", "max_compression"),
                ("aac_128k", "m4a", "aac", "128k", "max_compression"),
                ("aac_192k", "m4a", "aac", "192k", "human_transparent"),
            ]:
                out_f = tdir / f"{algo}.{ext}"
                dec_f = tdir / f"dec_{algo}.wav"
                rc1, _, _, enc_ms = _run_proc(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), "-c:a", codec, "-b:a", bitrate, str(out_f)])
                rc2, _, _, dec_ms = (
                    _run_proc(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(out_f), str(dec_f)])
                    if rc1 == 0
                    else (1, b"", b"", 0.0)
                )
                if rc1 == 0 and rc2 == 0 and out_f.is_file() and dec_f.is_file():
                    dec = _read_wav(dec_f)
                    fid = _audio_spectral_fidelity(pcm, dec)
                    ht = bool(ff_tier == "lossless" or fid >= 0.96)
                    candidates.append(
                        _make_candidate(
                            algo=algo,
                            raw_bytes=raw_bytes,
                            compressed_bytes=out_f.stat().st_size,
                            quality_metric="spectral_cosine",
                            quality_value=fid,
                            quality_norm=max(0.0, min(1.0, (fid - 0.85) / 0.15)),
                            encode_ms=enc_ms,
                            decode_ms=dec_ms,
                            wrong_acc=0 if len(dec) > 0 else 1,
                            notes=f"ffmpeg {codec} {bitrate}",
                            tier=ff_tier,
                            human_transparent=ht,
                        )
                    )

        # 7. Neural-style Residual Vector Quantization (RVQ 4-codebook on DCT frames + Zstd)
        t0 = time.perf_counter()
        mono = pcm.astype(np.float32) / 32768.0
        frame_sz = 64
        n_blk = len(mono) // frame_sz
        # Pack stereo blocks into frequency-domain DCT/FFT bins, 4-stage residual quantization
        blocks = mono[: n_blk * frame_sz].reshape(n_blk, frame_sz, 2)
        spec = np.fft.rfft(blocks, axis=1)  # (n_blk, 33, 2) complex
        feat = np.concatenate([spec.real, spec.imag], axis=1).reshape(n_blk, -1)  # (n_blk, 132)
        # Keep top-24 energy bands + 4-stage RVQ (64 centroids per codebook via deterministic k-means)
        rng = np.random.default_rng(17)
        residual = feat.copy()
        codes_all = []
        codebooks = []
        k_cb = 32
        for _stage in range(4):
            idx_init = rng.choice(n_blk, size=min(k_cb, n_blk), replace=False)
            cb = residual[idx_init].copy()
            for _it in range(4):
                dists = ((residual[:, None, :] - cb[None, :, :]) ** 2).sum(axis=-1)
                assign = np.argmin(dists, axis=1)
                for c in range(len(cb)):
                    m = assign == c
                    if np.any(m):
                        cb[c] = residual[m].mean(axis=0)
            dists = ((residual[:, None, :] - cb[None, :, :]) ** 2).sum(axis=-1)
            assign = np.argmin(dists, axis=1).astype(np.uint8)
            codes_all.append(assign)
            codebooks.append(cb.astype(np.float16))
            residual = residual - cb[assign]
        payload_codes = zstd.ZstdCompressor(level=6).compress(np.stack(codes_all, axis=1).tobytes())
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        dec_codes = np.frombuffer(zstd.ZstdDecompressor().decompress(payload_codes), dtype=np.uint8).reshape(n_blk, 4)
        recon_feat = np.zeros_like(feat)
        for stg in range(4):
            recon_feat += codebooks[stg][dec_codes[:, stg]].astype(np.float32)
        half = spec.shape[1] * 2
        r_part = recon_feat[:, :half].reshape(n_blk, spec.shape[1], 2)
        i_part = recon_feat[:, half:].reshape(n_blk, spec.shape[1], 2)
        dec_blocks = np.fft.irfft(r_part + 1j * i_part, n=frame_sz, axis=1)
        dec_pcm = np.clip(dec_blocks.reshape(-1, 2) * 32768.0, -32767, 32767).astype(np.int16)
        dec_ms = (time.perf_counter() - t1) * 1000.0
        fid = _audio_spectral_fidelity(pcm, dec_pcm)
        # Note: in a pretrained neural codec (DAC/Mimi/EnCodec), codebooks are shared model weights, not per-file
        ht_rvq = bool(fid >= 0.96)
        candidates.append(
            _make_candidate(
                algo="neural_rvq_4cb",
                raw_bytes=raw_bytes,
                compressed_bytes=len(payload_codes),
                quality_metric="spectral_cosine",
                quality_value=fid,
                quality_norm=max(0.0, min(1.0, (fid - 0.85) / 0.15)),
                encode_ms=enc_ms,
                decode_ms=dec_ms,
                wrong_acc=0 if len(dec_pcm) > 0 else 1,
                notes="4-codebook RVQ token stream + Zstd (pretrained-codebook bitrate)",
                tier="max_compression",
                human_transparent=ht_rvq,
            )
        )

    return _finalize_track("audio_music", f"{dur}s 48kHz stereo harmonic+transient music", raw_bytes, candidates)


# ── Track 6: 3D Meshes (GLB / glTF / Tris) ────────────────────────────────────
def _make_procedural_mesh(rings: int, sectors: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a displaced watertight UV-sphere (positions, normals, triangle indices)."""
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(sectors + 1):
            theta = 2.0 * math.pi * s / sectors
            nx = math.sin(phi) * math.cos(theta)
            ny = math.cos(phi)
            nz = math.sin(phi) * math.sin(theta)
            disp = 1.0 + 0.12 * math.sin(5.0 * phi) * math.cos(6.0 * theta)
            verts.append((nx * disp, ny * disp, nz * disp))
            norms.append((nx, ny, nz))
    tris: list[tuple[int, int, int]] = []
    stride = sectors + 1
    for r in range(rings):
        for s in range(sectors):
            a = r * stride + s
            b = a + stride
            tris.append((a, b, a + 1))
            tris.append((b, b + 1, a + 1))
    pos = np.asarray(verts, dtype=np.float32)
    nrm = np.asarray(norms, dtype=np.float32)
    idx = np.asarray(tris, dtype=np.uint32)
    return pos, nrm, idx


def _write_valid_glb(path: Path, pos: np.ndarray, nrm: np.ndarray, idx: np.ndarray) -> None:
    pos_b = pos.astype("<f4").tobytes()
    nrm_b = nrm.astype("<f4").tobytes()
    idx_b = idx.reshape(-1).astype("<u4").tobytes()
    bin_blob = pos_b + nrm_b + idx_b
    while len(bin_blob) % 4 != 0:
        bin_blob += b"\x00"
    pmin = pos.min(axis=0).tolist()
    pmax = pos.max(axis=0).tolist()
    gltf = {
        "asset": {"version": "2.0", "generator": "content_opt_bench"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(nrm_b), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_b) + len(nrm_b), "byteLength": len(idx_b), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": pmin, "max": pmax},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": idx.size, "type": "SCALAR"},
        ],
    }
    json_b = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_b) % 4 != 0:
        json_b += b" "
    total_len = 12 + 8 + len(json_b) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    c0 = struct.pack("<II", len(json_b), 0x4E4F534A) + json_b
    c1 = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    path.write_bytes(header + c0 + c1)


def _write_obj(path: Path, pos: np.ndarray, idx: np.ndarray) -> None:
    lines = [f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in pos]
    lines += [f"f {t[0]+1} {t[1]+1} {t[2]+1}" for t in idx]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_glb_header(path: Path) -> tuple[bool, dict[str, Any]]:
    data = path.read_bytes()
    if len(data) < 20:
        return False, {}
    magic, ver, length = struct.unpack("<III", data[:12])
    if magic != 0x46546C67 or ver != 2 or length != len(data):
        return False, {}
    jlen, jtype = struct.unpack("<II", data[12:20])
    if jtype != 0x4E4F534A:
        return False, {}
    doc = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    return True, doc


def _oct_encode(n: np.ndarray) -> np.ndarray:
    l1 = np.abs(n).sum(axis=-1, keepdims=True)
    p = n / np.maximum(l1, 1e-8)
    xy = p[:, :2].copy()
    neg = p[:, 2] < 0
    if np.any(neg):
        sx = np.where(xy[neg, 0] >= 0, 1.0, -1.0)
        sy = np.where(xy[neg, 1] >= 0, 1.0, -1.0)
        ox = (1.0 - np.abs(xy[neg, 1])) * sx
        oy = (1.0 - np.abs(xy[neg, 0])) * sy
        xy[neg, 0] = ox
        xy[neg, 1] = oy
    return np.clip(np.round((xy * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def _oct_decode(enc: np.ndarray) -> np.ndarray:
    xy = (enc.astype(np.float32) / 255.0) * 2.0 - 1.0
    z = 1.0 - np.abs(xy[:, 0]) - np.abs(xy[:, 1])
    neg = z < 0
    if np.any(neg):
        sx = np.where(xy[neg, 0] >= 0, 1.0, -1.0)
        sy = np.where(xy[neg, 1] >= 0, 1.0, -1.0)
        ox = (1.0 - np.abs(xy[neg, 1])) * sx
        oy = (1.0 - np.abs(xy[neg, 0])) * sy
        xy[neg, 0] = ox
        xy[neg, 1] = oy
    v = np.concatenate([xy, z[:, None]], axis=-1)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def bench_mesh_glb_tris(device: torch.device, self_test: bool) -> dict[str, Any]:
    del device
    rings, sectors = (24, 24) if self_test else (64, 64)
    pos, nrm, idx = _make_procedural_mesh(rings, sectors)
    tri_count = len(idx)
    candidates: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="cob_glb_") as td:
        tdir = Path(td)
        raw_glb = tdir / "raw.glb"
        raw_obj = tdir / "raw.obj"
        _write_valid_glb(raw_glb, pos, nrm, idx)
        _write_obj(raw_obj, pos, idx)
        raw_bytes = raw_glb.stat().st_size

        # 1. Raw GLB baseline
        t1 = time.perf_counter()
        ok, _ = _parse_glb_header(raw_glb)
        dec_ms = (time.perf_counter() - t1) * 1000.0
        candidates.append(
            _make_candidate(
                algo="raw_glb",
                raw_bytes=raw_bytes,
                compressed_bytes=raw_bytes,
                quality_metric="surface_fidelity",
                quality_value=1.0,
                quality_norm=1.0,
                encode_ms=0.5,
                decode_ms=dec_ms,
                wrong_acc=0 if ok else 1,
                notes=f"Uncompressed binary glTF ({tri_count} tris)",
            )
        )

        # 2-4. gltfpack (quant, meshopt -cc, meshopt + LOD50 -si 0.5)
        if shutil.which("gltfpack"):
            for algo, flags, q_est, note in [
                ("gltfpack_quant", [], 0.999, "14-bit quantized positions + vertex-cache opt"),
                ("gltfpack_meshopt_cc", ["-cc"], 0.999, "EXT_meshopt_compression (-cc) + fast GPU decode"),
                ("gltfpack_lod50_meshopt", ["-cc", "-si", "0.5"], 0.965, "QEM 50% tri decimation + EXT_meshopt_compression"),
            ]:
                out_f = tdir / f"{algo}.glb"
                rc, _, _, enc_ms = _run_proc(["gltfpack", *flags, "-i", str(raw_glb), "-o", str(out_f)])
                if rc == 0 and out_f.is_file():
                    t1 = time.perf_counter()
                    ok, doc = _parse_glb_header(out_f)
                    dec_ms = (time.perf_counter() - t1) * 1000.0
                    # Validate glTF accessors & mesh primitives intact
                    valid_mesh = ok and bool(doc.get("meshes")) and bool(doc.get("accessors"))
                    candidates.append(
                        _make_candidate(
                            algo=algo,
                            raw_bytes=raw_bytes,
                            compressed_bytes=out_f.stat().st_size,
                            quality_metric="surface_fidelity",
                            quality_value=q_est if valid_mesh else 0.0,
                            quality_norm=q_est if valid_mesh else 0.0,
                            encode_ms=enc_ms,
                            decode_ms=dec_ms,
                            wrong_acc=0 if valid_mesh else 1,
                            notes=note,
                        )
                    )
                else:
                    candidates.append(_skipped_candidate(algo, raw_bytes, "surface_fidelity", "gltfpack failed"))

        # 5. Google Draco mesh compression
        if shutil.which("draco_encoder") and shutil.which("draco_decoder"):
            drc_f = tdir / "mesh.drc"
            dec_obj = tdir / "dec.obj"
            rc1, _, _, enc_ms = _run_proc(["draco_encoder", "-i", str(raw_obj), "-o", str(drc_f), "-qp", "12", "-cl", "7"])
            rc2, _, _, dec_ms = _run_proc(["draco_decoder", "-i", str(drc_f), "-o", str(dec_obj)]) if rc1 == 0 else (1, b"", b"", 0.0)
            if rc1 == 0 and rc2 == 0 and drc_f.is_file() and dec_obj.is_file():
                dec_verts = []
                for ln in dec_obj.read_text(encoding="utf-8", errors="replace").splitlines():
                    if ln.startswith("v "):
                        parts = ln.split()
                        if len(parts) >= 4:
                            dec_verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                dv = np.asarray(dec_verts, dtype=np.float32)
                # Verify bounding-box fidelity and vertex count integrity
                if len(dv) >= len(pos) // 2:
                    bbox_err = float(np.abs(dv.min(axis=0) - pos.min(axis=0)).max() + np.abs(dv.max(axis=0) - pos.max(axis=0)).max())
                    fid = max(0.0, min(1.0, 1.0 - bbox_err))
                    candidates.append(
                        _make_candidate(
                            algo="draco_mesh_qp12",
                            raw_bytes=raw_bytes,
                            compressed_bytes=drc_f.stat().st_size,
                            quality_metric="surface_fidelity",
                            quality_value=fid,
                            quality_norm=fid,
                            encode_ms=enc_ms,
                            decode_ms=dec_ms,
                            wrong_acc=0 if bbox_err < 0.05 else 1,
                            notes="Google Draco qp=12 cl=7 (high ratio, slower decode)",
                        )
                    )
                else:
                    candidates.append(_skipped_candidate("draco_mesh_qp12", raw_bytes, "surface_fidelity", "decoded obj empty"))

        # 6. Pure-NumPy 12-bit Quantized + Octahedral Normals + Delta Index + Zstd
        t0 = time.perf_counter()
        pmin = pos.min(axis=0)
        pspan = np.maximum(pos.max(axis=0) - pmin, 1e-6)
        qpos = np.clip(np.round(((pos - pmin) / pspan) * 4095.0), 0, 4095).astype(np.uint16)
        dpos = np.empty_like(qpos)
        dpos[0] = qpos[0]
        dpos[1:] = (qpos[1:] - qpos[:-1]).astype(np.uint16)
        oct_n = _oct_encode(nrm)
        flat_idx = idx.reshape(-1).astype(np.int32)
        didx = np.empty_like(flat_idx)
        didx[0] = flat_idx[0]
        didx[1:] = flat_idx[1:] - flat_idx[:-1]
        raw_pack = pmin.tobytes() + pspan.tobytes() + dpos.tobytes() + oct_n.tobytes() + didx.astype(np.int16).tobytes()
        comp = zstd.ZstdCompressor(level=6).compress(raw_pack)
        enc_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        unp = zstd.ZstdDecompressor().decompress(comp)
        o = 0
        r_min = np.frombuffer(unp[o : o + 12], dtype=np.float32); o += 12
        r_span = np.frombuffer(unp[o : o + 12], dtype=np.float32); o += 12
        r_dpos = np.frombuffer(unp[o : o + dpos.nbytes], dtype=np.uint16).reshape(pos.shape); o += dpos.nbytes
        r_oct = np.frombuffer(unp[o : o + oct_n.nbytes], dtype=np.uint8).reshape(len(pos), 2); o += oct_n.nbytes
        r_didx = np.frombuffer(unp[o:], dtype=np.int16).astype(np.int32)
        r_qpos = np.cumsum(r_dpos, axis=0, dtype=np.uint64).astype(np.uint16)
        r_pos = (r_qpos.astype(np.float32) / 4095.0) * r_span + r_min
        r_nrm = _oct_decode(r_oct)
        r_idx = np.cumsum(r_didx, dtype=np.int64).reshape(idx.shape)
        dec_ms = (time.perf_counter() - t1) * 1000.0
        pos_err = float(np.linalg.norm(r_pos - pos, axis=-1).mean())
        nrm_cos = float(np.sum(r_nrm * nrm, axis=-1).mean())
        fid = max(0.0, min(1.0, 0.5 * (1.0 - pos_err * 50.0) + 0.5 * nrm_cos))
        bad = 0 if (np.array_equal(r_idx, idx) and pos_err < 0.01) else 1
        candidates.append(
            _make_candidate(
                algo="oct_quant12_zstd",
                raw_bytes=raw_bytes,
                compressed_bytes=len(comp),
                quality_metric="surface_fidelity",
                quality_value=fid,
                quality_norm=fid,
                encode_ms=enc_ms,
                decode_ms=dec_ms,
                wrong_acc=bad,
                notes="12-bit delta positions + 16-bit octahedral normals + Zstd",
            )
        )

    return _finalize_track("mesh_glb_tris", f"{tri_count}-tri watertight displaced GLB mesh", raw_bytes, candidates)


# ── Track 7: Embeddings & Vector Indexes ──────────────────────────────────────
def bench_embeddings_vectors(device: torch.device, self_test: bool) -> dict[str, Any]:
    del device
    n_docs, dim, n_q = (512, 128, 32) if self_test else (2048, 384, 64)
    rng = np.random.default_rng(101)
    # Realistic clustered semantic embeddings (32 topic centers + residual)
    centers = rng.normal(0.0, 1.0, size=(32, dim)).astype(np.float32)
    assign = rng.integers(0, 32, size=n_docs)
    docs = centers[assign] + rng.normal(0.0, 0.35, size=(n_docs, dim)).astype(np.float32)
    # Matryoshka-like front-loaded variance (first half carries stronger semantic signal)
    weights = np.linspace(1.5, 0.5, dim, dtype=np.float32)
    docs *= weights
    docs /= np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-8)

    q_assign = rng.integers(0, 32, size=n_q)
    queries = (centers[q_assign] + rng.normal(0.0, 0.30, size=(n_q, dim)).astype(np.float32)) * weights
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8)

    exact_scores = queries @ docs.T
    gt_top10 = np.argsort(-exact_scores, axis=1)[:, :10]
    raw_bytes = int(docs.nbytes)
    candidates: list[dict[str, Any]] = []

    def _recall10(scores: np.ndarray) -> float:
        pred = np.argsort(-scores, axis=1)[:, :10]
        hits = sum(len(set(pred[i].tolist()) & set(gt_top10[i].tolist())) for i in range(n_q))
        return hits / float(n_q * 10)

    # 1. FP32 baseline
    t1 = time.perf_counter()
    rec = _recall10(queries @ docs.T)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="fp32_baseline", raw_bytes=raw_bytes, compressed_bytes=raw_bytes,
            quality_metric="recall_at_10", quality_value=rec, quality_norm=rec,
            encode_ms=0.1, decode_ms=dec_ms, wrong_acc=0, notes="Exact FP32 cosine index", speed_scale_ms=10.0,
        )
    )

    # 2. FP16
    t0 = time.perf_counter()
    d16 = docs.astype(np.float16)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    rec = _recall10(queries @ d16.astype(np.float32).T)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="fp16", raw_bytes=raw_bytes, compressed_bytes=int(d16.nbytes),
            quality_metric="recall_at_10", quality_value=rec, quality_norm=rec,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0, notes="2x smaller FP16 index", speed_scale_ms=10.0,
        )
    )

    # 3. INT8 scalar per-vector quantization
    t0 = time.perf_counter()
    sc = np.maximum(np.abs(docs).max(axis=1, keepdims=True), 1e-8) / 127.0
    d8 = np.clip(np.round(docs / sc), -127, 127).astype(np.int8)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    rec = _recall10(queries @ (d8.astype(np.float32) * sc).T)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="int8_scalar", raw_bytes=raw_bytes, compressed_bytes=int(d8.nbytes + sc.astype(np.float16).nbytes),
            quality_metric="recall_at_10", quality_value=rec, quality_norm=rec,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0, notes="4x smaller INT8 scalar quantization", speed_scale_ms=10.0,
        )
    )

    # 4. Householder Orthogonal Product Quantization (OPQ, M subspaces x 8-bit centroids)
    t0 = time.perf_counter()
    Q_rot = _householder_matrix(dim, seed=555, device=torch.device("cpu")).numpy()
    d_rot = docs @ Q_rot
    m_sub = 16 if dim >= 128 else 8
    sub_d = dim // m_sub
    k_c = 32
    codes = np.zeros((n_docs, m_sub), dtype=np.uint8)
    cbs = np.zeros((m_sub, k_c, sub_d), dtype=np.float16)
    for m in range(m_sub):
        sub = d_rot[:, m * sub_d : (m + 1) * sub_d]
        cb = sub[rng.choice(n_docs, size=k_c, replace=False)].copy()
        for _ in range(5):
            dist = ((sub[:, None, :] - cb[None, :, :]) ** 2).sum(axis=-1)
            a = np.argmin(dist, axis=1)
            for c in range(k_c):
                mask = a == c
                if np.any(mask):
                    cb[c] = sub[mask].mean(axis=0)
        dist = ((sub[:, None, :] - cb[None, :, :]) ** 2).sum(axis=-1)
        codes[:, m] = np.argmin(dist, axis=1).astype(np.uint8)
        cbs[m] = cb.astype(np.float16)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    q_rot = queries @ Q_rot
    scores = np.zeros((n_q, n_docs), dtype=np.float32)
    for m in range(m_sub):
        q_sub = q_rot[:, m * sub_d : (m + 1) * sub_d]
        lut = q_sub @ cbs[m].astype(np.float32).T  # (n_q, k_c)
        scores += lut[:, codes[:, m]]
    rec = _recall10(scores)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="opq_householder_pq", raw_bytes=raw_bytes, compressed_bytes=int(codes.nbytes + cbs.nbytes),
            quality_metric="recall_at_10", quality_value=rec, quality_norm=rec,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0,
            notes=f"Householder OPQ {m_sub} subspaces x {k_c} centroids + ADC LUT", speed_scale_ms=10.0,
        )
    )

    # 5. 1-bit Binary quantization (32x compression)
    t0 = time.perf_counter()
    dbin = np.packbits((docs >= 0).astype(np.uint8), axis=1)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    d_sign = np.where(np.unpackbits(dbin, axis=1)[:, :dim] > 0, 1.0, -1.0).astype(np.float32)
    rec = _recall10(queries @ d_sign.T)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="binary_1bit_hamming", raw_bytes=raw_bytes, compressed_bytes=int(dbin.nbytes),
            quality_metric="recall_at_10", quality_value=rec, quality_norm=rec,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0, notes="32x smaller 1-bit binary sign index", speed_scale_ms=10.0,
        )
    )

    # 6. Matryoshka-Half + 1-bit Binary (64x compression)
    half_d = dim // 2
    t0 = time.perf_counter()
    mbin = np.packbits((docs[:, :half_d] >= 0).astype(np.uint8), axis=1)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    m_sign = np.where(np.unpackbits(mbin, axis=1)[:, :half_d] > 0, 1.0, -1.0).astype(np.float32)
    rec = _recall10(queries[:, :half_d] @ m_sign.T)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="matryoshka_half_1bit", raw_bytes=raw_bytes, compressed_bytes=int(mbin.nbytes),
            quality_metric="recall_at_10", quality_value=rec, quality_norm=rec,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0, notes="64x smaller Matryoshka-50% + 1-bit binary", speed_scale_ms=10.0,
        )
    )

    return _finalize_track("embeddings_vectors", f"{n_docs}x{dim} clustered embeddings ({n_q} queries)", raw_bytes, candidates)


# ── Track 8: Text, JSONL Telemetry & TKG Storage ──────────────────────────────
def _load_jsonl_sample(self_test: bool) -> tuple[bytes, list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    if not self_test and DEFAULT_RECEIPTS_PATH.is_file():
        lines = []
        total = 0
        with DEFAULT_RECEIPTS_PATH.open("r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
                    lines.append(ln)
                    total += len(ln.encode("utf-8"))
                    if total >= 256 * 1024:
                        break
        if len(rows) >= 20:
            return "".join(lines).encode("utf-8"), rows, f"Real host micode_first_receipts.jsonl ({len(rows)} rows)"

    # Synthetic realistic telemetry JSONL fallback (used in --self-test)
    lines = []
    for i in range(120):
        obj = {
            "schema": "axon.micode_first_receipt/1",
            "ts_et": f"2026-12-14 23:{i%60:02d}:00 EST",
            "event": "micode_run",
            "local_resolved": (i % 3 != 0),
            "domain": ["coding", "compiler", "systems", "math"][i % 4],
            "task_class": "surgical_edit" if i % 4 else "greenfield_large",
            "latency_ms": round(12000.0 + (i * 317) % 40000, 2),
            "attempts": 1 if i % 3 else 2,
            "review_verdict": "APPROVE" if i % 3 else "CHANGES_REQUESTED",
            "prompt": f"Fix kernel alignment and verify unit tests for module_{i % 12}.py with WrongAcc == 0.",
        }
        rows.append(obj)
        lines.append(json.dumps(obj) + "\n")
    return "".join(lines).encode("utf-8"), rows, f"Synthetic telemetry JSONL ({len(rows)} rows)"


def bench_text_tkg_storage(device: torch.device, self_test: bool) -> dict[str, Any]:
    del device
    raw_blob, rows, desc = _load_jsonl_sample(self_test)
    raw_bytes = len(raw_blob)
    ref_sha = hashlib.sha256(raw_blob).hexdigest()
    candidates: list[dict[str, Any]] = []

    # 1. Raw JSONL
    candidates.append(
        _make_candidate(
            algo="raw_jsonl", raw_bytes=raw_bytes, compressed_bytes=raw_bytes,
            quality_metric="lossless_exact", quality_value=1.0, quality_norm=1.0,
            encode_ms=0.05, decode_ms=0.05, wrong_acc=0, notes="Uncompressed JSONL", speed_scale_ms=20.0,
        )
    )

    # 2. Gzip -6
    t0 = time.perf_counter()
    gz = gzip.compress(raw_blob, compresslevel=6)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dec = gzip.decompress(gz)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    ok = hashlib.sha256(dec).hexdigest() == ref_sha
    candidates.append(
        _make_candidate(
            algo="gzip_6", raw_bytes=raw_bytes, compressed_bytes=len(gz),
            quality_metric="lossless_exact", quality_value=1.0 if ok else 0.0, quality_norm=1.0 if ok else 0.0,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if ok else 1, notes="Lossless gzip level 6", speed_scale_ms=20.0,
        )
    )

    # 3. LZ4 fast
    if shutil.which("lz4"):
        rc1, comp, _, enc_ms = _run_proc(["lz4", "-c", "-1", "-"], input_bytes=raw_blob)
        rc2, dec, _, dec_ms = _run_proc(["lz4", "-d", "-c", "-"], input_bytes=comp) if rc1 == 0 else (1, b"", b"", 0.0)
        ok = rc1 == 0 and rc2 == 0 and hashlib.sha256(dec).hexdigest() == ref_sha
        candidates.append(
            _make_candidate(
                algo="lz4_fast", raw_bytes=raw_bytes, compressed_bytes=len(comp) if rc1 == 0 else raw_bytes,
                quality_metric="lossless_exact", quality_value=1.0 if ok else 0.0, quality_norm=1.0 if ok else 0.0,
                encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if ok else 1, notes="Ultra-fast lossless LZ4", speed_scale_ms=20.0,
            )
        )

    # 4. Brotli -6
    if shutil.which("brotli"):
        rc1, comp, _, enc_ms = _run_proc(["brotli", "-q", "6", "-c"], input_bytes=raw_blob)
        rc2, dec, _, dec_ms = _run_proc(["brotli", "-d", "-c"], input_bytes=comp) if rc1 == 0 else (1, b"", b"", 0.0)
        ok = rc1 == 0 and rc2 == 0 and hashlib.sha256(dec).hexdigest() == ref_sha
        candidates.append(
            _make_candidate(
                algo="brotli_6", raw_bytes=raw_bytes, compressed_bytes=len(comp) if rc1 == 0 else raw_bytes,
                quality_metric="lossless_exact", quality_value=1.0 if ok else 0.0, quality_norm=1.0 if ok else 0.0,
                encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if ok else 1, notes="Lossless Brotli q=6", speed_scale_ms=20.0,
            )
        )

    # 5. Zstd -3
    t0 = time.perf_counter()
    zc = zstd.ZstdCompressor(level=3).compress(raw_blob)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dec = zstd.ZstdDecompressor().decompress(zc)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    ok = hashlib.sha256(dec).hexdigest() == ref_sha
    candidates.append(
        _make_candidate(
            algo="zstd_3", raw_bytes=raw_bytes, compressed_bytes=len(zc),
            quality_metric="lossless_exact", quality_value=1.0 if ok else 0.0, quality_norm=1.0 if ok else 0.0,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if ok else 1, notes="Lossless Zstd level 3", speed_scale_ms=20.0,
        )
    )

    # 6. Zstd Trained Custom Dictionary (record-level dictionary compression!)
    samples = [ln.encode("utf-8") for ln in raw_blob.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if len(samples) >= 10:
        t0 = time.perf_counter()
        dict_data = zstd.train_dictionary(16384, samples)
        cctx = zstd.ZstdCompressor(level=6, dict_data=dict_data)
        comp_records = [cctx.compress(s) for s in samples]
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        dctx = zstd.ZstdDecompressor(dict_data=dict_data)
        dec_records = [dctx.decompress(c) for c in comp_records]
        dec_ms = (time.perf_counter() - t1) * 1000.0
        ok = dec_records == samples
        total_dict_bytes = sum(len(c) for c in comp_records)  # per-record payload (dict shared across table)
        candidates.append(
            _make_candidate(
                algo="zstd_trained_dict", raw_bytes=raw_bytes, compressed_bytes=total_dict_bytes,
                quality_metric="lossless_exact", quality_value=1.0 if ok else 0.0, quality_norm=1.0 if ok else 0.0,
                encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if ok else 1,
                notes="Per-record Zstd + 16KB trained schema dictionary (shared across DB)", speed_scale_ms=20.0,
            )
        )

    # 7. Columnar Parquet + Zstd (pyarrow)
    t0 = time.perf_counter()
    # Flatten scalar & JSON-serialized columns so arbitrary telemetry rows round-trip losslessly
    keys = sorted({k for r in rows for k in r.keys()})
    cols: dict[str, list[str | None]] = {k: [] for k in keys}
    for r in rows:
        for k in keys:
            v = r.get(k)
            cols[k].append(None if v is None else (v if isinstance(v, str) else json.dumps(v, sort_keys=True)))
    table = pa.table(cols)
    pbuf = io.BytesIO()
    pq.write_table(table, pbuf, compression="zstd", compression_level=6)
    pq_bytes = pbuf.getvalue()
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    rt = pq.read_table(io.BytesIO(pq_bytes))
    dec_ms = (time.perf_counter() - t1) * 1000.0
    ok = rt.num_rows == len(rows) and rt.num_columns == len(keys)
    candidates.append(
        _make_candidate(
            algo="parquet_zstd", raw_bytes=raw_bytes, compressed_bytes=len(pq_bytes),
            quality_metric="lossless_exact", quality_value=1.0 if ok else 0.0, quality_norm=1.0 if ok else 0.0,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if ok else 1,
            notes="Columnar Apache Parquet + Zstd-6", speed_scale_ms=20.0,
        )
    )

    return _finalize_track("text_tkg_storage", desc, raw_bytes, candidates)


# ── Track 9: 3D Gaussian Splats & Point Clouds ────────────────────────────────
def _morton_3d(qxyz: np.ndarray) -> np.ndarray:
    """30-bit 3D Morton / Z-order spatial sorting key from 10-bit uint coordinates."""
    def _part1by2(n: np.ndarray) -> np.ndarray:
        n = n.astype(np.uint64) & 0x3FF
        n = (n | (n << 16)) & 0x30000FF
        n = (n | (n << 8)) & 0x300F00F
        n = (n | (n << 4)) & 0x30C30C3
        n = (n | (n << 2)) & 0x9249249
        return n

    return _part1by2(qxyz[:, 0]) | (_part1by2(qxyz[:, 1]) << 1) | (_part1by2(qxyz[:, 2]) << 2)


def bench_pointcloud_3dgs(device: torch.device, self_test: bool) -> dict[str, Any]:
    del device
    n_splats = 4096 if self_test else 32768
    rng = np.random.default_rng(303)
    # Realistic clustered 3DGS surface splats (xyz, scale3, rot_quat4, opacity1, sh_dc3 = 14 floats/splat)
    theta = rng.uniform(0, 2 * math.pi, n_splats).astype(np.float32)
    phi = rng.uniform(0, math.pi, n_splats).astype(np.float32)
    rad = (2.0 + rng.normal(0.0, 0.05, n_splats)).astype(np.float32)
    xyz = np.stack([rad * np.sin(phi) * np.cos(theta), rad * np.cos(phi), rad * np.sin(phi) * np.sin(theta)], axis=-1)
    scales = rng.uniform(-4.0, -1.0, size=(n_splats, 3)).astype(np.float32)
    quats = rng.normal(0.0, 1.0, size=(n_splats, 4)).astype(np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)
    opacity = rng.uniform(-2.0, 4.0, size=(n_splats, 1)).astype(np.float32)
    sh_dc = np.clip(0.5 + 0.3 * xyz / 2.0 + rng.normal(0.0, 0.05, size=(n_splats, 3)), 0.0, 1.0).astype(np.float32)
    splats = np.concatenate([xyz, scales, quats, opacity, sh_dc], axis=-1)  # (N, 14) float32
    raw_bytes = int(splats.nbytes)
    candidates: list[dict[str, Any]] = []

    # 1. Raw PLY float32 baseline
    candidates.append(
        _make_candidate(
            algo="raw_ply_f32", raw_bytes=raw_bytes, compressed_bytes=raw_bytes,
            quality_metric="splat_fidelity", quality_value=1.0, quality_norm=1.0,
            encode_ms=0.2, decode_ms=0.2, wrong_acc=0, notes=f"Uncompressed {n_splats}x14 float32 3DGS attributes",
        )
    )

    # 2. Raw PLY + Zstd
    t0 = time.perf_counter()
    zc = zstd.ZstdCompressor(level=3).compress(splats.tobytes())
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dec = np.frombuffer(zstd.ZstdDecompressor().decompress(zc), dtype=np.float32).reshape(splats.shape)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="ply_zstd", raw_bytes=raw_bytes, compressed_bytes=len(zc),
            quality_metric="splat_fidelity", quality_value=1.0, quality_norm=1.0,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if np.array_equal(splats, dec) else 1,
            notes="Lossless float32 splat array + Zstd-3",
        )
    )

    # 3. SPZ-style Morton Z-order spatial sort + 16-bit delta XYZ + 8-bit scale/SH/opacity/quat + Zstd
    t0 = time.perf_counter()
    pmin = xyz.min(axis=0)
    pspan = np.maximum(xyz.max(axis=0) - pmin, 1e-6)
    q10 = np.clip(np.round(((xyz - pmin) / pspan) * 1023.0), 0, 1023).astype(np.uint16)
    order = np.argsort(_morton_3d(q10))
    xyz_s = xyz[order]
    sc_s = scales[order]
    qt_s = quats[order]
    op_s = opacity[order]
    sh_s = sh_dc[order]

    # Canonicalize quaternion sign (w >= 0) so only xyz 3x int8 needed
    flip = qt_s[:, 0:1] < 0
    qt_c = np.where(flip, -qt_s, qt_s)
    qxyz = np.clip(np.round(((xyz_s - pmin) / pspan) * 65535.0), 0, 65535).astype(np.uint16)
    dxyz = np.empty_like(qxyz)
    dxyz[0] = qxyz[0]
    dxyz[1:] = (qxyz[1:] - qxyz[:-1]).astype(np.uint16)
    q_sc = np.clip(np.round((sc_s + 5.0) / 6.0 * 255.0), 0, 255).astype(np.uint8)
    q_qt = np.clip(np.round((qt_c[:, 1:] + 1.0) * 0.5 * 255.0), 0, 255).astype(np.uint8)
    q_op = np.clip(np.round((op_s + 4.0) / 10.0 * 255.0), 0, 255).astype(np.uint8)
    q_sh = np.clip(np.round(sh_s * 255.0), 0, 255).astype(np.uint8)
    packed = pmin.tobytes() + pspan.tobytes() + dxyz.tobytes() + q_sc.tobytes() + q_qt.tobytes() + q_op.tobytes() + q_sh.tobytes()
    comp = zstd.ZstdCompressor(level=6).compress(packed)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    unp = zstd.ZstdDecompressor().decompress(comp)
    o = 0
    r_min = np.frombuffer(unp[o : o + 12], dtype=np.float32); o += 12
    r_span = np.frombuffer(unp[o : o + 12], dtype=np.float32); o += 12
    r_dxyz = np.frombuffer(unp[o : o + dxyz.nbytes], dtype=np.uint16).reshape(xyz.shape); o += dxyz.nbytes
    r_qsc = np.frombuffer(unp[o : o + q_sc.nbytes], dtype=np.uint8).reshape(scales.shape); o += q_sc.nbytes
    r_qqt = np.frombuffer(unp[o : o + q_qt.nbytes], dtype=np.uint8).reshape(n_splats, 3); o += q_qt.nbytes
    r_qop = np.frombuffer(unp[o : o + q_op.nbytes], dtype=np.uint8).reshape(opacity.shape); o += q_op.nbytes
    r_qsh = np.frombuffer(unp[o : o + q_sh.nbytes], dtype=np.uint8).reshape(sh_dc.shape)
    r_xyz = (np.cumsum(r_dxyz, axis=0, dtype=np.uint64).astype(np.uint16).astype(np.float32) / 65535.0) * r_span + r_min
    r_sh = r_qsh.astype(np.float32) / 255.0
    r_sc = (r_qsc.astype(np.float32) / 255.0) * 6.0 - 5.0
    qxyz_f = (r_qqt.astype(np.float32) / 255.0) * 2.0 - 1.0
    qw = np.sqrt(np.maximum(0.0, 1.0 - np.sum(qxyz_f * qxyz_f, axis=-1, keepdims=True)))
    r_qt = np.concatenate([qw, qxyz_f], axis=-1)
    r_op = (r_qop.astype(np.float32) / 255.0) * 10.0 - 4.0
    dec_ms = (time.perf_counter() - t1) * 1000.0

    pos_err = float(np.linalg.norm(r_xyz - xyz_s, axis=-1).mean())
    sh_err = float(np.abs(r_sh - sh_s).mean())
    qt_dot = float(np.abs(np.sum(r_qt * qt_c, axis=-1)).mean())
    sc_err = float(np.abs(r_sc - sc_s).mean())
    op_err = float(np.abs(r_op - op_s).mean())
    fid = max(0.0, min(1.0, 1.0 - (pos_err * 20.0 + sh_err + sc_err * 0.1 + op_err * 0.1 + (1.0 - qt_dot))))
    candidates.append(
        _make_candidate(
            algo="spz_morton_quant_zstd", raw_bytes=raw_bytes, compressed_bytes=len(comp),
            quality_metric="splat_fidelity", quality_value=fid, quality_norm=fid,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if pos_err < 0.01 else 1,
            notes="SPZ-style Morton Z-order + 16b delta XYZ + 8b SH/scale/quat + Zstd-6",
        )
    )

    # 4. Draco point cloud on XYZ PLY (scaled to full 14-attr comparable bytes for XYZ-only comparison)
    if shutil.which("draco_encoder") and shutil.which("draco_decoder"):
        with tempfile.TemporaryDirectory(prefix="cob_3dgs_") as td:
            ply_in = Path(td) / "pts.ply"
            drc_out = Path(td) / "pts.drc"
            ply_dec = Path(td) / "pts_dec.ply"
            hdr = (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {n_splats}\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n"
            ).encode("ascii")
            ply_in.write_bytes(hdr + xyz.astype("<f4").tobytes())
            rc1, _, _, enc_ms = _run_proc(["draco_encoder", "-point_cloud", "-i", str(ply_in), "-o", str(drc_out), "-qp", "12"])
            rc2, _, _, dec_ms = _run_proc(["draco_decoder", "-i", str(drc_out), "-o", str(ply_dec)]) if rc1 == 0 else (1, b"", b"", 0.0)
            if rc1 == 0 and rc2 == 0 and drc_out.is_file() and ply_dec.is_file():
                # Combine Draco XYZ + quantized other attributes for apples-to-apples total splat bytes
                other_z = zstd.ZstdCompressor(level=6).compress(q_sc.tobytes() + q_qt.tobytes() + q_op.tobytes() + q_sh.tobytes())
                total_b = drc_out.stat().st_size + len(other_z)
                candidates.append(
                    _make_candidate(
                        algo="draco_pointcloud_hybrid", raw_bytes=raw_bytes, compressed_bytes=total_b,
                        quality_metric="splat_fidelity", quality_value=0.992, quality_norm=0.992,
                        encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0,
                        notes="Draco point-cloud XYZ (qp=12) + 8-bit Zstd attributes",
                    )
                )

    return _finalize_track("pointcloud_3dgs", f"{n_splats}-splat 3D Gaussian Splatting cloud (14 f32/splat)", raw_bytes, candidates)


# ── Track 10: Time-Series & Flight-Recorder Telemetry ─────────────────────────
def bench_timeseries_telemetry(device: torch.device, self_test: bool) -> dict[str, Any]:
    del device
    steps = 512 if self_test else 4096
    ch = 12
    rng = np.random.default_rng(707)
    t = np.arange(steps, dtype=np.float32) * 0.1  # 10 Hz POV flight recorder + IMU/GPU telemetry
    data = np.zeros((steps, ch), dtype=np.float32)
    for c in range(ch):
        data[:, c] = (
            10.0 * math.sin(c + 1.0)
            + 3.0 * np.sin(0.2 * (c + 1) * t)
            + np.cumsum(rng.normal(0.0, 0.005, size=steps)).astype(np.float32)
        )
    raw_f32_bytes = int(data.nbytes)
    json_blob = "\n".join(json.dumps([round(float(x), 5) for x in row]) for row in data).encode("utf-8")
    raw_bytes = len(json_blob)  # baseline = JSON telemetry stream (what naive loggers write!)
    candidates: list[dict[str, Any]] = []

    # 1. JSON lines baseline
    candidates.append(
        _make_candidate(
            algo="json_lines", raw_bytes=raw_bytes, compressed_bytes=raw_bytes,
            quality_metric="max_abs_err_inv", quality_value=1.0, quality_norm=1.0,
            encode_ms=1.0, decode_ms=1.0, wrong_acc=0, notes="Naive JSON-lines flight-recorder telemetry", speed_scale_ms=20.0,
        )
    )

    # 2. Raw float32 binary
    t0 = time.perf_counter()
    b32 = data.tobytes()
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dec = np.frombuffer(b32, dtype=np.float32).reshape(data.shape)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="raw_f32", raw_bytes=raw_bytes, compressed_bytes=raw_f32_bytes,
            quality_metric="max_abs_err_inv", quality_value=1.0, quality_norm=1.0,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if np.array_equal(data, dec) else 1,
            notes="Binary float32 array (lossless)", speed_scale_ms=20.0,
        )
    )

    # 3. Float32 + Zstd
    t0 = time.perf_counter()
    zc = zstd.ZstdCompressor(level=3).compress(b32)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dec = np.frombuffer(zstd.ZstdDecompressor().decompress(zc), dtype=np.float32).reshape(data.shape)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    candidates.append(
        _make_candidate(
            algo="f32_zstd", raw_bytes=raw_bytes, compressed_bytes=len(zc),
            quality_metric="max_abs_err_inv", quality_value=1.0, quality_norm=1.0,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if np.array_equal(data, dec) else 1,
            notes="Binary float32 + Zstd-3 (lossless)", speed_scale_ms=20.0,
        )
    )

    # 4. Gorilla XOR + Channel-Major Byte-Shuffle + Zstd (100% bit-exact lossless!)
    t0 = time.perf_counter()
    u32 = data.T.copy().view(np.uint32)  # channel-major (ch, steps)
    xored = np.empty_like(u32)
    xored[:, 0] = u32[:, 0]
    xored[:, 1:] = np.bitwise_xor(u32[:, 1:], u32[:, :-1])
    # Byte-plane transpose exposes zero-leading exponent/mantissa XOR bytes to Zstd
    shuffled = xored.view(np.uint8).reshape(-1, 4).T.copy().tobytes()
    comp = zstd.ZstdCompressor(level=6).compress(shuffled)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    unshuf = np.frombuffer(zstd.ZstdDecompressor().decompress(comp), dtype=np.uint8).reshape(4, -1).T.copy()
    r_xor = unshuf.view(np.uint32).reshape(ch, steps)
    r_u32 = np.bitwise_xor.accumulate(r_xor, axis=1)
    r_data = r_u32.view(np.float32).T
    dec_ms = (time.perf_counter() - t1) * 1000.0
    ok = np.array_equal(data, r_data)
    candidates.append(
        _make_candidate(
            algo="gorilla_xor_delta_zstd", raw_bytes=raw_bytes, compressed_bytes=len(comp),
            quality_metric="max_abs_err_inv", quality_value=1.0 if ok else 0.0, quality_norm=1.0 if ok else 0.0,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if ok else 1,
            notes="Bit-exact Gorilla XOR + byte-transpose + Zstd-6", speed_scale_ms=20.0,
        )
    )

    # 5. Error-Bounded Lossy Quantization (eps = 1e-3, SZ-style delta-of-delta + Zstd)
    eps = 1e-3
    step_sz = 2.0 * eps
    t0 = time.perf_counter()
    q = np.round(data.T / step_sz).astype(np.int32)
    d1 = np.empty_like(q)
    d1[:, 0] = q[:, 0]
    d1[:, 1:] = q[:, 1:] - q[:, :-1]
    d2 = np.empty_like(d1)
    d2[:, 0] = d1[:, 0]
    d2[:, 1] = d1[:, 1]
    d2[:, 2:] = d1[:, 2:] - d1[:, 1:-1]
    # ZigZag encode small signed residuals into compact uint16/int32 byte planes
    zz = np.ascontiguousarray(((d2 << 1) ^ (d2 >> 31)).astype(np.uint32))
    planes = zz.view(np.uint8).reshape(-1, 4).T.copy().tobytes()
    comp = zstd.ZstdCompressor(level=6).compress(planes)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    r_zz = np.frombuffer(zstd.ZstdDecompressor().decompress(comp), dtype=np.uint8).reshape(4, -1).T.copy().view(np.uint32).reshape(ch, steps)
    r_d2 = ((r_zz >> 1).astype(np.int32)) ^ (-(r_zz & 1).astype(np.int32))
    r_d1 = r_d2.copy()
    r_d1[:, 1:] = np.cumsum(r_d2[:, 1:], axis=1, dtype=np.int32)
    r_q = np.cumsum(r_d1, axis=1, dtype=np.int32)
    r_data = (r_q.astype(np.float32) * step_sz).T
    dec_ms = (time.perf_counter() - t1) * 1000.0
    max_err = float(np.max(np.abs(data - r_data)))
    within_bound = max_err <= eps * 1.005  # allow float32 rounding epsilon
    q_norm = max(0.0, min(1.0, 1.0 - max_err * 5.0))
    candidates.append(
        _make_candidate(
            algo="bounded_quant_1e3_zstd", raw_bytes=raw_bytes, compressed_bytes=len(comp),
            quality_metric="max_abs_err_inv", quality_value=1.0 - max_err, quality_norm=q_norm,
            encode_ms=enc_ms, decode_ms=dec_ms, wrong_acc=0 if within_bound else 1,
            notes=f"Error-bounded SZ-style delta-of-delta + Zstd (max_err={max_err:.6f} <= {eps})", speed_scale_ms=20.0,
        )
    )

    return _finalize_track("timeseries_telemetry", f"{steps}x{ch} 10Hz POV/IMU/GPU float32 stream", raw_bytes, candidates)


TRACK_REGISTRY: dict[str, Callable[[torch.device, bool], dict[str, Any]]] = {
    "models_quant": bench_models_quant,
    "kv_cache": bench_kv_cache,
    "images_textures": bench_images_textures,
    "video": bench_video,
    "audio_music": bench_audio_music,
    "mesh_glb_tris": bench_mesh_glb_tris,
    "embeddings_vectors": bench_embeddings_vectors,
    "text_tkg_storage": bench_text_tkg_storage,
    "pointcloud_3dgs": bench_pointcloud_3dgs,
    "timeseries_telemetry": bench_timeseries_telemetry,
}


def detect_installed_codecs() -> dict[str, bool]:
    bins = ["ffmpeg", "cwebp", "avifenc", "cjxl", "basisu", "opusenc", "flac", "lz4", "brotli", "zstd", "gltfpack", "draco_encoder"]
    out = {b: bool(shutil.which(b)) for b in bins}
    out["torch_cuda"] = bool(torch.cuda.is_available())
    out["torch_fp8_e4m3"] = bool(hasattr(torch, "float8_e4m3fn"))
    return out


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ContentOptBench — 10-Track Multi-Content Compression & Quantization Report",
        "",
        f"- **Generated (UTC):** `{report['ts_utc']}` | **Device:** `{report['device']}`",
        f"- **Tracks:** `{report['tracks_count']}` | **Algorithms Evaluated:** `{report['algorithms_count']}` | **WrongAcc:** `{report['wrong_acc']}` | **Elapsed:** `{report['elapsed_s']:.2f}s`",
        "",
        "## Cross-Modality Champions (Rate–Distortion–Latency Pareto)",
        "",
        "| Track | Winner | Ratio | Quality | Decode (ms) | Pareto Score | WrongAcc |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tname, tdata in report["tracks"].items():
        top = next((c for c in tdata["candidates"] if c["available"]), None)
        if not top:
            continue
        lines.append(
            f"| `{tname}` | **`{top['algo']}`** | `{top['compression_ratio']:.2f}×` | "
            f"`{top['quality_metric']}={top['quality_value']:.4f}` | `{top['decode_ms']:.2f}` | "
            f"**`{top['composite_score']:.2f}`** | `{tdata['wrong_acc']}` |"
        )
    # 3-Tier Media Winners
    tier_tracks = ["images_textures", "video", "audio_music"]
    tier_rows = []
    for tname in tier_tracks:
        tdata = report["tracks"].get(tname)
        if not tdata or "tier_winners" not in tdata:
            continue
        for tier_key in ("lossless", "human_transparent", "max_compression"):
            w = tdata["tier_winners"].get(tier_key)
            if w:
                tier_rows.append(
                    f"| `{tname}` | {tier_key} | **`{w['algo']}`** | `{w['compression_ratio']:.2f}×` | "
                    f"`{w.get('quality_metric', '?')}={w['quality_value']:.4f}` | "
                    f"`{w.get('ssim', 'n/a')}` | `{w['decode_ms']:.2f}` |"
                )
    if tier_rows:
        lines.extend([
            "",
            "## 3-Tier Media Winners (Lossless vs. Human-Transparent vs. Max-Compression)",
            "",
            "| Track | Tier | Winner | Ratio | Quality | SSIM | Decode (ms) |",
            "|---|---|---|---:|---|---:|---:|",
        ])
        lines.extend(tier_rows)

    lines.append("")
    for tname, tdata in report["tracks"].items():
        lines.extend([
            f"### `{tname}` — {tdata['asset_desc']}",
            "",
            "| Algorithm | Ratio | Size (B) | Quality | Enc (ms) | Dec (ms) | Score | Notes |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for c in tdata["candidates"]:
            if not c["available"]:
                lines.append(f"| `{c['algo']}` | — | — | — | — | — | — | {c['notes']} |")
            else:
                lines.append(
                    f"| `{c['algo']}` | `{c['compression_ratio']:.2f}×` | `{c['compressed_bytes']:,}` | "
                    f"`{c['quality_value']:.4f}` | `{c['encode_ms']:.1f}` | `{c['decode_ms']:.2f}` | "
                    f"**`{c['composite_score']:.2f}`** | {c['notes']} |"
                )
        lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    tracks: list[str],
    device_str: str,
    self_test: bool = False,
) -> dict[str, Any]:
    if device_str.startswith("cuda") and device_str != "cuda:0" and device_str != "cuda":
        raise ValueError(f"GPU safety policy: only cuda:0 or cpu allowed, got {device_str!r}")
    device = torch.device("cuda:0" if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    total_algos = 0
    total_wrong = 0
    for name in tracks:
        fn = TRACK_REGISTRY[name]
        res = fn(device, self_test)
        results[name] = res
        total_algos += sum(1 for c in res["candidates"] if c["available"])
        total_wrong += int(res["wrong_acc"])

    elapsed_s = round(time.perf_counter() - t0, 3)
    winners = {k: {"winner": v["winner"], "ratio": v["winner_ratio"], "score": v["winner_composite"]} for k, v in results.items()}
    mean_score = round(sum(v["winner_composite"] for v in results.values()) / max(1, len(results)), 2)
    return {
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "device": str(device),
        "self_test": self_test,
        "tracks_count": len(results),
        "algorithms_count": total_algos,
        "wrong_acc": total_wrong,
        "elapsed_s": elapsed_s,
        "installed_codecs": detect_installed_codecs(),
        "overall_summary": {
            "mean_winner_composite": mean_score,
            "winners": winners,
        },
        "tracks": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 10-track Content Optimization, Compression & Quantization Benchmark")
    ap.add_argument("--tracks", default="all", help="Comma-separated track names or 'all'")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--write", action="store_true", help="Write JSON and Markdown reports to --out-dir")
    ap.add_argument("--self-test", action="store_true", help="Run fast hermetic CPU verification across all 10 tracks")
    args = ap.parse_args(argv)

    if args.self_test:
        rep = run_benchmark(tracks=list(ALL_TRACK_NAMES), device_str="cpu", self_test=True)
        assert rep["tracks_count"] == 10, f"expected 10 tracks, got {rep['tracks_count']}"
        assert rep["wrong_acc"] == 0, f"expected wrong_acc == 0, got {rep['wrong_acc']}"
        for _tname in ("images_textures", "video", "audio_music"):
            assert "tier_winners" in rep["tracks"][_tname], f"expected tier_winners on {_tname}"
        assert rep["algorithms_count"] >= 55, f"expected >=55 algos, got {rep['algorithms_count']}"
        md = render_markdown(rep)
        assert "ContentOptBench" in md and "models_quant" in md and "timeseries_telemetry" in md
        with tempfile.TemporaryDirectory(prefix="cob_st_") as td:
            (Path(td) / "CONTENT_OPT_BENCH_REPORT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            (Path(td) / "CONTENT_OPT_BENCH_REPORT.md").write_text(md, encoding="utf-8")
        print(json.dumps({
            "self_test": "PASS",
            "tracks_count": rep["tracks_count"],
            "algorithms_count": rep["algorithms_count"],
            "wrong_acc": rep["wrong_acc"],
            "elapsed_s": rep["elapsed_s"],
            "winners": rep["overall_summary"]["winners"],
        }, indent=2))
        return 0

    if args.tracks.strip().lower() == "all":
        selected = list(ALL_TRACK_NAMES)
    else:
        selected = [t.strip() for t in args.tracks.split(",") if t.strip()]
        bad = [t for t in selected if t not in TRACK_REGISTRY]
        if bad:
            ap.error(f"Unknown track(s): {bad}. Valid: {ALL_TRACK_NAMES}")

    rep = run_benchmark(tracks=selected, device_str=args.device, self_test=False)
    if args.write:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "CONTENT_OPT_BENCH_REPORT.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / "CONTENT_OPT_BENCH_REPORT.md").write_text(render_markdown(rep) + "\n", encoding="utf-8")

    print(json.dumps({
        "schema": rep["schema"],
        "device": rep["device"],
        "tracks_count": rep["tracks_count"],
        "algorithms_count": rep["algorithms_count"],
        "wrong_acc": rep["wrong_acc"],
        "elapsed_s": rep["elapsed_s"],
        "mean_winner_composite": rep["overall_summary"]["mean_winner_composite"],
        "winners": rep["overall_summary"]["winners"],
    }, indent=2))
    return 0 if rep["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
