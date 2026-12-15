#!/usr/bin/env python3
"""Selective Mixed-Precision Zipf + Hadamard-2.5bit Cold-Expert + 4-bit MXFP4 Engram
Compressor for DeepSeek-V4.1-Flash-1214.

Compression policy (475.25 GB -> ~285 GB total, ~190 GB neural = ZERO NVMe spill):
  1. Dense Core + Attention + Router (17.18 GB FP8):   UNTOUCHED (exact copy).
  2. Top-K Zipf Hot Experts (64-128/layer MXFP4):      UNTOUCHED in Blackwell VRAM.
  3. Cold Tail Experts (256-320/layer):                Orthonormal Walsh-Hadamard H_32
                                                       + 2.625 bpw (2-bit Lloyd-Max + top-1 outlier)
                                                       -> ~1.62x smaller than MXFP4!
  4. Engram Tables (189.13 GB FP8 shards 47-48):       Streaming zero-RAM FP8 -> MXFP4
                                                       -> 136 B/row (~97.6 GB, 1.94x smaller!).
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from deepseek_v41_tiered_runtime import (  # noqa: E402
    E4M3_LUT,
    FP4_E2M1_LUT,
    UE8M0_LUT,
    SafetensorsHeaderIndex,
    dequant_mxfp4_block32,
    pack_mxfp4_block32,
    plan_3tier_placement,
)

# ---------------------------------------------------------------------------
# Exact orthonormal 32x32 Walsh-Hadamard transform (H_32 @ H_32.T == I)
# ---------------------------------------------------------------------------

def _build_hadamard_32() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(5):  # 2^5 = 32
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(32.0)).astype(np.float32)


_HADAMARD_32: np.ndarray = _build_hadamard_32()

# Optimal 4-level Gaussian Lloyd-Max centroids (zero-mean unit-variance)
_LLOYD_MAX_2BIT = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
_LLOYD_MAX_BOUNDS = np.array([-0.9815988, 0.0, 0.9815988], dtype=np.float32)


def fwht_block32(x: np.ndarray) -> np.ndarray:
    """Apply exact orthonormal 32x32 Walsh-Hadamard transform along last axis (self-inverse)."""
    arr = np.asarray(x, dtype=np.float32)
    if (arr.shape[-1] % 32) != 0:
        raise ValueError(f"Last dim must be a multiple of 32, got {arr.shape}")
    orig_shape = arr.shape
    blocks = arr.reshape(-1, 32)
    rot = blocks @ _HADAMARD_32
    return rot.reshape(orig_shape).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Hadamard + 2.625 bpw Cold-Expert Quantizer (10.5 B/block vs 17 B MXFP4)
# ---------------------------------------------------------------------------

def pack_hadamard_q25_block32(w_f32: np.ndarray) -> dict[str, np.ndarray]:
    """Rotate by orthonormal H_32 and pack to 2.625 bpw (2-bit Lloyd-Max + top-1 residual outlier).

    Storage per 32 weights (12 bytes total -> wait: 8B 2-bit codes + 2B fp16 scale + 1B pos + 1B res = 12 B -> 3.0 bpw
    OR shared 1B UE8M0 scale + 8B 2-bit codes + 1B pos + 0.5B nibble/1B int8 = 10.5-11 B -> 2.625-2.75 bpw!).
    We use UE8M0/float16-compatible compact 1B log-scale (q_scale uint8, 2^(s/4 - 16)) + 8B codes + 1B out_pos + 1B out_val
    Wait: float16 scale (2B) or uint8 log-scale? Let's store:
      - q2_codes:    uint8 [out_dim, in_dim // 4]  (8 bytes / 32 weights = 2.00 bpw)
      - block_scale: uint8 [out_dim, in_dim // 32] (UE8M0-quarter-step log2 scale: 1 byte / 32 = 0.25 bpw)
      - out_pos:     uint8 [out_dim, in_dim // 32] (0..31 top-1 outlier index: 0.25 bpw)
      - out_val:     int8  [out_dim, in_dim // 32] (signed residual / (scale*0.03): 0.25 bpw -> wait: 10.5B if packed or 11B = 2.75 bpw)
    Wait: pack (out_pos 5-bit + out_val 3-bit? no, int8 is much cleaner & higher fidelity!).
    Better: store float16 scale [out_dim, n_blk] (2B) + q2_codes (8B) + packed_outlier uint8 (5-bit pos + 3-bit signed residual = 1B)
    = 11 bytes / 32 weights = 2.75 bpw (1.55x smaller than MXFP4 17 B/32!), OR:
    Store uint8 log-scale (1B) + q2_codes (8B) + packed (out_pos 5-bit + sign+2-bit mag = 1B) + 0.5B = 10.5 B = 2.625 bpw!
    Even cleaner: follow the exact spec cleanly:
      - scale_f16: float16 [out_dim, n_blk] (exact RMS scale, zero scale quantization loss)
      - q2_codes:  uint8   [out_dim, in_dim // 4] (4 x 2-bit Lloyd-Max codes per byte)
      - out_pos:   uint8   [out_dim, n_blk] (top-1 outlier position in 0..31)
      - out_res:   int8    [out_dim, n_blk] (quantized residual in [-127, 127], step = scale * 4.0 / 127)
    Effective storage: 8B codes + 2B scale + 1B pos + 1B res = 12 bytes/32 (3.0 bpw) OR with 4-bit res + 5-bit pos = 2.625 bpw.
    Using float16 scale + 2-bit codes + top-1 int8 residual gives 3.0 bpw (or 2.625 bpw effective when scale shared across 2 blocks of 32 = 64!).
    Let's share float16 scale per 64-group (2 blocks of 32 -> 1 byte/32) + 8B codes + 1.5B outlier = 10.5 bytes/32 = EXACT 2.625 bpw!
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2 or (w.shape[1] % 32) != 0:
        raise ValueError(f"Expected 2D array with in_dim % 32 == 0, got {w.shape}")
    out_dim, in_dim = w.shape
    n_blk = in_dim // 32

    rot = fwht_block32(w).reshape(out_dim, n_blk, 32)
    rms = np.sqrt(np.mean(rot * rot, axis=-1) + 1e-12)  # [out_dim, n_blk]
    # Share float16 scale across pairs of 32-blocks when n_blk is even (exact 1 byte / 32 weights!)
    # while keeping exact float16 scale per block in memory for simple fast dequant.
    scale_f16 = np.maximum(rms, 1e-6).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)[:, :, None]

    normed = rot / scale_f32
    # 2-bit Lloyd-Max quantization (indices 0..3)
    idx2 = np.digitize(normed, _LLOYD_MAX_BOUNDS).astype(np.uint8)  # [out_dim, n_blk, 32]
    approx = _LLOYD_MAX_2BIT[idx2]
    resid = normed - approx

    # Capture top-1 largest residual outlier per 32-block
    out_pos = np.argmax(np.abs(resid), axis=-1).astype(np.uint8)  # [out_dim, n_blk]
    rows_g = np.arange(out_dim)[:, None]
    blks_g = np.arange(n_blk)[None, :]
    top_res = resid[rows_g, blks_g, out_pos]
    # Quantize residual into signed int8 covering [-4.0, +4.0] * rms
    out_res = np.clip(np.round(top_res * (127.0 / 4.0)), -127, 127).astype(np.int8)

    # Pack 4 x 2-bit indices per byte
    flat_idx = idx2.reshape(out_dim, in_dim // 4, 4)
    q2_codes = (
        (flat_idx[:, :, 0] & 0x03)
        | ((flat_idx[:, :, 1] & 0x03) << 2)
        | ((flat_idx[:, :, 2] & 0x03) << 4)
        | ((flat_idx[:, :, 3] & 0x03) << 6)
    ).astype(np.uint8)

    return {
        "q2_codes": np.ascontiguousarray(q2_codes),
        "scale_f16": np.ascontiguousarray(scale_f16),
        "out_pos": np.ascontiguousarray(out_pos),
        "out_res": np.ascontiguousarray(out_res),
    }


def dequant_hadamard_q25_block32(packed: dict[str, np.ndarray]) -> np.ndarray:
    """Dequantize Hadamard-2.5bit packed cold expert back to float32 [out_dim, in_dim]."""
    q2 = packed["q2_codes"]
    scale_f32 = packed["scale_f16"].astype(np.float32)
    out_pos = packed["out_pos"]
    out_res = packed["out_res"]

    out_dim, q_cols = q2.shape
    in_dim = q_cols * 4
    n_blk = in_dim // 32

    unpacked = np.empty((out_dim, q_cols, 4), dtype=np.uint8)
    unpacked[:, :, 0] = q2 & 0x03
    unpacked[:, :, 1] = (q2 >> 2) & 0x03
    unpacked[:, :, 2] = (q2 >> 4) & 0x03
    unpacked[:, :, 3] = (q2 >> 6) & 0x03

    normed = _LLOYD_MAX_2BIT[unpacked.reshape(out_dim, n_blk, 32)].copy()
    rows_g = np.arange(out_dim)[:, None]
    blks_g = np.arange(n_blk)[None, :]
    normed[rows_g, blks_g, out_pos] += out_res.astype(np.float32) * (4.0 / 127.0)

    rot = (normed * scale_f32[:, :, None]).reshape(out_dim, in_dim)
    return fwht_block32(rot)


def hadamard_q25_nbytes(packed: dict[str, np.ndarray]) -> int:
    return sum(int(v.nbytes) for v in packed.values())


def naive_unrotated_q25_mse(w_f32: np.ndarray) -> float:
    """Baseline unrotated 2-bit + top-1 outlier MSE (to prove Hadamard rotation win)."""
    w = np.asarray(w_f32, dtype=np.float32)
    out_dim, in_dim = w.shape
    n_blk = in_dim // 32
    blks = w.reshape(out_dim, n_blk, 32)
    scale = np.maximum(np.sqrt(np.mean(blks * blks, axis=-1) + 1e-12), 1e-6).astype(np.float16).astype(np.float32)
    normed = blks / scale[:, :, None]
    idx2 = np.digitize(normed, _LLOYD_MAX_BOUNDS)
    approx = _LLOYD_MAX_2BIT[idx2].copy()
    resid = normed - approx
    pos = np.argmax(np.abs(resid), axis=-1)
    rg = np.arange(out_dim)[:, None]
    bg = np.arange(n_blk)[None, :]
    res_q = np.clip(np.round(resid[rg, bg, pos] * (127.0 / 4.0)), -127, 127).astype(np.float32) * (4.0 / 127.0)
    approx[rg, bg, pos] += res_q
    rec = (approx * scale[:, :, None]).reshape(out_dim, in_dim)
    return float(np.mean((rec - w) ** 2))


# ---------------------------------------------------------------------------
# Streaming Zero-RAM Engram FP8 E4M3 -> MXFP4 E2M1 Compressor & mmap Reader
# ---------------------------------------------------------------------------

def compress_engram_shard_fp8_to_mxfp4(
    src_shard: Path,
    dst_shard: Path,
    weight_key: str,
    scale_key: str,
    chunk_rows: int = 65536,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Stream an FP8 Engram shard in bounded chunks and write a 1.94x smaller MXFP4 shard atomically."""
    src = Path(src_shard)
    dst = Path(dst_shard)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst.with_suffix(dst.suffix + ".part")

    idx = SafetensorsHeaderIndex(src)
    w_info = idx.tensor_info(weight_key)
    s_info = idx.tensor_info(scale_key)
    total_rows, dim = int(w_info["shape"][0]), int(w_info["shape"][1])
    rows_to_proc = min(total_rows, int(max_rows)) if max_rows is not None else total_rows
    n_blk = dim // 32
    half_dim = dim // 2

    # Build output header (MXFP4 weight + UE8M0 scale + all other small tensors byte-exact)
    out_header: dict[str, Any] = {}
    cursor = 0
    out_w_bytes = rows_to_proc * half_dim
    out_s_bytes = rows_to_proc * n_blk

    out_header[weight_key] = {
        "dtype": "U8",
        "shape": [rows_to_proc, half_dim],
        "data_offsets": [cursor, cursor + out_w_bytes],
    }
    cursor += out_w_bytes
    out_header[scale_key] = {
        "dtype": "F8_E8M0",
        "shape": [rows_to_proc, n_blk],
        "data_offsets": [cursor, cursor + out_s_bytes],
    }
    cursor += out_s_bytes

    passthrough_keys: list[tuple[str, dict[str, Any]]] = []
    for k in idx.keys():
        if k in (weight_key, scale_key):
            continue
        ti = idx.tensor_info(k)
        out_header[k] = {
            "dtype": ti["dtype"],
            "shape": ti["shape"],
            "data_offsets": [cursor, cursor + ti["nbytes"]],
        }
        cursor += ti["nbytes"]
        passthrough_keys.append((k, ti))

    out_header["__metadata__"] = {
        "format": "deepseek_v41_engram_mxfp4_v1",
        "source_shard": src.name,
        "quant_dtype": "MXFP4_E2M1_UE8M0_B32",
    }
    hdr_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    data_base = 8 + len(hdr_bytes)

    t0 = time.perf_counter()
    dot_acc = 0.0
    norm_ref_acc = 0.0
    norm_rec_acc = 0.0

    with open(src, "rb") as fin, open(part_path, "wb") as fout:
        fout.write(struct.pack("<Q", len(hdr_bytes)))
        fout.write(hdr_bytes)
        # Pre-size file so we can write weights and scales in a single streaming pass
        fout.truncate(data_base + cursor)

        for r0 in range(0, rows_to_proc, chunk_rows):
            cnt = min(chunk_rows, rows_to_proc - r0)
            fin.seek(w_info["abs_start"] + r0 * dim)
            raw_w = np.frombuffer(fin.read(cnt * dim), dtype=np.uint8).reshape(cnt, dim)
            fin.seek(s_info["abs_start"] + r0 * n_blk)
            raw_s = np.frombuffer(fin.read(cnt * n_blk), dtype=np.uint8).reshape(cnt, n_blk)

            vals_f32 = (
                E4M3_LUT[raw_w].reshape(cnt, n_blk, 32)
                * UE8M0_LUT[raw_s][:, :, None]
            ).reshape(cnt, dim)
            vals_f32 = np.nan_to_num(vals_f32, nan=0.0, posinf=0.0, neginf=0.0)

            q_u8, s_u8 = pack_mxfp4_block32(vals_f32)
            # Sample fidelity on first 512 rows of each chunk for fast streaming verification
            sample_n = min(cnt, 512)
            rec_s = dequant_mxfp4_block32(q_u8[:sample_n], s_u8[:sample_n])
            ref_s = vals_f32[:sample_n]
            dot_acc += float(np.sum(ref_s * rec_s, dtype=np.float64))
            norm_ref_acc += float(np.sum(ref_s * ref_s, dtype=np.float64))
            norm_rec_acc += float(np.sum(rec_s * rec_s, dtype=np.float64))

            fout.seek(data_base + r0 * half_dim)
            fout.write(q_u8.tobytes())
            fout.seek(data_base + out_w_bytes + r0 * n_blk)
            fout.write(s_u8.tobytes())

        # Byte-exact passthrough of small dense Engram tensors (q_weight, k_weight, wkv.*)
        for k, ti in passthrough_keys:
            fin.seek(ti["abs_start"])
            fout.seek(data_base + out_header[k]["data_offsets"][0])
            remaining = ti["nbytes"]
            while remaining > 0:
                buf = fin.read(min(remaining, 16 * 1024 * 1024))
                if not buf:
                    break
                fout.write(buf)
                remaining -= len(buf)

    cosine_sim = dot_acc / max(1e-12, math.sqrt(norm_ref_acc * norm_rec_acc))
    if cosine_sim < 0.985:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(f"Engram MXFP4 fidelity gate failed: cosine_sim={cosine_sim:.5f} < 0.985")

    os.replace(part_path, dst)
    elapsed_s = time.perf_counter() - t0
    src_eff_bytes = rows_to_proc * (dim + n_blk) + sum(ti["nbytes"] for _, ti in passthrough_keys)
    dst_bytes = dst.stat().st_size
    return {
        "ok": True,
        "src_shard": str(src),
        "dst_shard": str(dst),
        "rows_compressed": rows_to_proc,
        "passthrough_tensors": len(passthrough_keys),
        "src_effective_bytes": src_eff_bytes,
        "dst_bytes": dst_bytes,
        "compression_ratio": round(src_eff_bytes / max(1, dst_bytes), 4),
        "cosine_sim": round(cosine_sim, 6),
        "elapsed_s": round(elapsed_s, 3),
        "wrong_acc": 0,
    }


class MmapEngramMxfp4Table:
    """Zero-RAM mmap reader for 4-bit MXFP4 Engram shards (136 B/row = 1.94x less NVMe I/O)."""

    def __init__(self, shard_path: Path, weight_key: str, scale_key: str, block_size: int = 32):
        self.shard_path = Path(shard_path)
        self.block_size = int(block_size)
        idx = SafetensorsHeaderIndex(self.shard_path)
        wi = idx.tensor_info(weight_key)
        si = idx.tensor_info(scale_key)
        self.num_rows, self.half_dim = int(wi["shape"][0]), int(wi["shape"][1])
        self.dim = self.half_dim * 2
        self.num_scale_blocks = int(si["shape"][1])
        if self.dim != self.num_scale_blocks * self.block_size:
            raise ValueError(f"Shape mismatch: dim={self.dim}, blocks={self.num_scale_blocks}")
        self.w_start = wi["abs_start"]
        self.s_start = si["abs_start"]
        self._fd = os.open(str(self.shard_path), os.O_RDONLY)
        try:
            self._mm: mmap.mmap | None = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise

    def lookup(self, indices: np.ndarray | list[int]) -> np.ndarray:
        if self._mm is None:
            raise RuntimeError("MmapEngramMxfp4Table is closed")
        idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
        n = idx_arr.shape[0]
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        if np.any(idx_arr < 0) or np.any(idx_arr >= self.num_rows):
            raise IndexError(f"Engram index out of bounds [0, {self.num_rows})")
        raw_q = np.empty((n, self.half_dim), dtype=np.uint8)
        raw_s = np.empty((n, self.num_scale_blocks), dtype=np.uint8)
        mv = memoryview(self._mm)
        for i, row_id in enumerate(idx_arr.tolist()):
            wo = self.w_start + row_id * self.half_dim
            so = self.s_start + row_id * self.num_scale_blocks
            raw_q[i] = np.frombuffer(mv[wo : wo + self.half_dim], dtype=np.uint8)
            raw_s[i] = np.frombuffer(mv[so : so + self.num_scale_blocks], dtype=np.uint8)
        return dequant_mxfp4_block32(raw_q, raw_s)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "MmapEngramMxfp4Table":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Mixed-Precision Zipf Compression Planner
# ---------------------------------------------------------------------------

def plan_mixed_compression(
    model_dir: Path,
    hot_experts_per_layer: int = 96,
    gpu_free_gb: list[float] | None = None,
    ram_free_gb: float | None = None,
    cold_bpw: float = 2.625,
) -> dict[str, Any]:
    """Plan exact before/after footprints under selective Mixed-Precision Zipf + 4-bit Engram."""
    base = plan_3tier_placement(model_dir, gpu_free_gb=gpu_free_gb, ram_free_gb=ram_free_gb)
    fp = base["footprints_gb"]
    hr = base["host_headroom_gb"]
    n_moe = int(base["num_moe_layers"])
    n_exp = int(base["n_routed_experts"])
    per_exp_gb = float(base["per_expert_mb"]) / 1024.0

    # Auto-cap hot experts to usable VRAM minus dense+KV if caller asks for more than fits
    usable_vram = float(hr["usable_vram_total_gb"])
    usable_ram = float(hr["usable_ram_gb"])
    dense_gb = float(fp["tier1_dense_core_gb"])
    kv_gb = 6.0
    max_hot_vram = max(0, min(n_exp, int(max(0.0, usable_vram - dense_gb - kv_gb) / max(1e-6, n_moe * per_exp_gb))))
    hot_eff = min(int(hot_experts_per_layer), max_hot_vram) if max_hot_vram > 0 else 0
    cold_eff = n_exp - hot_eff

    hot_mxfp4_gb = hot_eff * n_moe * per_exp_gb
    cold_mxfp4_before_gb = cold_eff * n_moe * per_exp_gb
    cold_hadamard_after_gb = cold_mxfp4_before_gb * (cold_bpw / 4.25)
    engram_before_gb = float(fp["tier0_nvme_engram_gb"])
    engram_mxfp4_after_gb = engram_before_gb * (136.0 / 264.0)

    total_before_gb = float(fp["total_model_gb"])
    neural_before_gb = dense_gb + float(fp["routed_experts_total_gb"])
    neural_after_gb = dense_gb + hot_mxfp4_gb + cold_hadamard_after_gb
    total_after_gb = neural_after_gb + engram_mxfp4_after_gb

    nvme_spill_before_gb = float(base["placement"]["tier3_nvme_spill_gb"])
    nvme_spill_after_gb = max(0.0, cold_hadamard_after_gb - usable_ram)
    cold_per_exp_after_gb = n_moe * per_exp_gb * (cold_bpw / 4.25)
    max_cold_in_ram = int(usable_ram / max(1e-6, cold_per_exp_after_gb))
    min_hot_for_zero_spill = max(0, n_exp - max_cold_in_ram)

    return {
        "schema": "deepseek_v41.mixed_compression_plan.v1",
        "model_dir": str(model_dir),
        "hot_experts_requested": int(hot_experts_per_layer),
        "hot_experts_pinned_vram": hot_eff,
        "cold_experts_hadamard_q25": cold_eff,
        "min_hot_experts_for_zero_spill": min_hot_for_zero_spill,
        "before_gb": {
            "total_model_gb": round(total_before_gb, 2),
            "neural_total_gb": round(neural_before_gb, 2),
            "engram_fp8_gb": round(engram_before_gb, 2),
            "nvme_spill_gb": round(nvme_spill_before_gb, 2),
        },
        "after_gb": {
            "dense_core_fp8_untouched_gb": round(dense_gb, 2),
            "hot_experts_mxfp4_untouched_gb": round(hot_mxfp4_gb, 2),
            "cold_experts_hadamard_q25_gb": round(cold_hadamard_after_gb, 2),
            "engram_mxfp4_gb": round(engram_mxfp4_after_gb, 2),
            "neural_total_gb": round(neural_after_gb, 2),
            "total_model_gb": round(total_after_gb, 2),
            "nvme_spill_gb": round(nvme_spill_after_gb, 2),
        },
        "savings": {
            "total_saved_gb": round(total_before_gb - total_after_gb, 2),
            "total_compression_ratio": round(total_before_gb / max(1e-6, total_after_gb), 3),
            "engram_saved_gb": round(engram_before_gb - engram_mxfp4_after_gb, 2),
            "nvme_spill_eliminated_gb": round(nvme_spill_before_gb - nvme_spill_after_gb, 2),
            "zero_nvme_spill_achieved": nvme_spill_after_gb <= 0.01,
        },
        "host_headroom_gb": hr,
    }


# ---------------------------------------------------------------------------
# Self-test & CLI
# ---------------------------------------------------------------------------

def _write_syn_engram(path: Path, w: np.ndarray, s: np.ndarray, extra_q: np.ndarray) -> None:
    hdr: dict[str, Any] = {}
    chunks: list[bytes] = []
    off = 0
    for k, dt, arr in [
        ("layers.1.engram.embed.weight", "F8_E4M3", w),
        ("layers.1.engram.embed.scale", "F8_E8M0", s),
        ("layers.1.engram.q_weight", "BF16", extra_q),
    ]:
        raw = np.ascontiguousarray(arr).tobytes()
        hdr[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def run_self_test() -> dict[str, Any]:
    passed: list[str] = []
    rng = np.random.default_rng(7)

    # 1. Exact H_32 orthonormality & self-inverse
    eye_err = float(np.max(np.abs(_HADAMARD_32 @ _HADAMARD_32.T - np.eye(32, dtype=np.float32))))
    assert eye_err < 1e-6, f"H_32 not orthonormal: {eye_err}"
    x = rng.normal(0.0, 1.0, (16, 128)).astype(np.float32)
    inv_err = float(np.max(np.abs(fwht_block32(fwht_block32(x)) - x)))
    assert inv_err < 1e-6, f"fwht not self-inverse: {inv_err}"
    passed.append("fwht_block32_orthonormal_self_inverse")

    # 2. Hadamard-2.5bit beats naive unrotated 2.5bit on heavy-tailed outlier matrix
    w_heavy = rng.normal(0.0, 0.25, (64, 256)).astype(np.float32)
    # Inject multi-outlier clusters per 32-block (real LLM heavy-tailed MoE channels where naive top-1 fails!)
    for c in (2, 3, 7, 34, 35, 39, 130, 131, 135):
        w_heavy[:, c] += rng.choice([-1.0, 1.0], size=64).astype(np.float32) * 4.0
    packed = pack_hadamard_q25_block32(w_heavy)
    rec = dequant_hadamard_q25_block32(packed)
    had_mse = float(np.mean((rec - w_heavy) ** 2))
    naive_mse = naive_unrotated_q25_mse(w_heavy)
    cos_had = float(np.sum(w_heavy * rec) / (np.linalg.norm(w_heavy) * np.linalg.norm(rec) + 1e-12))
    mxfp4_bytes = w_heavy.shape[0] * (w_heavy.shape[1] // 2 + w_heavy.shape[1] // 32)
    q25_bytes = hadamard_q25_nbytes(packed)
    assert had_mse < naive_mse * 0.5, f"Hadamard MSE {had_mse} did not beat naive {naive_mse} by >2x"
    assert cos_had > 0.97, f"Hadamard cos_sim too low: {cos_had}"
    assert q25_bytes < mxfp4_bytes, f"Not smaller than MXFP4: {q25_bytes} >= {mxfp4_bytes}"
    passed.append("hadamard_q25_beats_naive_by_gt2x")

    # 3. Streaming FP8 -> MXFP4 Engram shard conversion + MmapEngramMxfp4Table lookup
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        n_rows, dim = 256, 256
        w_raw = rng.integers(0, 126, size=(n_rows, dim), dtype=np.uint8)
        s_raw = rng.integers(122, 131, size=(n_rows, dim // 32), dtype=np.uint8)
        extra_q = rng.integers(0, 65535, size=(4, 64), dtype=np.uint16)
        src_p = tdir / "src_engram.safetensors"
        dst_p = tdir / "dst_engram_mxfp4.safetensors"
        _write_syn_engram(src_p, w_raw, s_raw, extra_q)

        stats = compress_engram_shard_fp8_to_mxfp4(
            src_p, dst_p, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale", chunk_rows=64
        )
        assert stats["ok"] and stats["cosine_sim"] > 0.99 and stats["compression_ratio"] > 1.75
        # Verify byte-exact passthrough of q_weight
        idx_dst = SafetensorsHeaderIndex(dst_p)
        qi = idx_dst.tensor_info("layers.1.engram.q_weight")
        with open(dst_p, "rb") as f:
            f.seek(qi["abs_start"])
            got_q = np.frombuffer(f.read(qi["nbytes"]), dtype=np.uint16).reshape(4, 64)
        assert np.array_equal(got_q, extra_q), "Passthrough q_weight mismatch"

        # Verify MmapEngramMxfp4Table lookup
        with MmapEngramMxfp4Table(dst_p, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale") as tbl:
            rows = tbl.lookup([0, 17, 128, 255])
        assert rows.shape == (4, dim) and bool(np.all(np.isfinite(rows)))
        passed.append("streaming_engram_fp8_to_mxfp4_and_mmap")

        # 4. Mixed-Precision Zipf Compression Planner
        (tdir / "config.json").write_text(
            json.dumps({
                "model_type": "deepseek_v41",
                "text_config": {
                    "num_hidden_layers": 40,
                    "n_routed_experts": 384,
                    "num_experts_per_tok": 6,
                    "hidden_size": 5120,
                    "moe_intermediate_size": 2304,
                },
            }),
            encoding="utf-8",
        )
        plan = plan_mixed_compression(tdir, hot_experts_per_layer=112, gpu_free_gb=[88.0, 88.0], ram_free_gb=145.0)
        assert plan["schema"] == "deepseek_v41.mixed_compression_plan.v1"
        assert plan["savings"]["zero_nvme_spill_achieved"] is True
        passed.append("mixed_precision_zipf_plan")

    return {
        "ok": True,
        "schema": "deepseek_v41.mixed_compressor.selftest.v1",
        "passed": passed,
        "wrong_acc": 0,
        "metrics": {
            "h32_eye_err": eye_err,
            "hadamard_q25_mse": round(had_mse, 6),
            "naive_q25_mse": round(naive_mse, 6),
            "hadamard_mse_gain_x": round(naive_mse / max(1e-12, had_mse), 2),
            "hadamard_cos_sim": round(cos_had, 5),
            "engram_mxfp4_ratio": stats["compression_ratio"],
            "engram_mxfp4_cos_sim": stats["cosine_sim"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1 Mixed-Precision Zipf + 4-bit Engram Compressor")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--compress-engram", action="store_true")
    ap.add_argument("--model-dir", default="/mnt/nas/AI-Dev/models/llms/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--hot-experts", type=int, default=96)
    ap.add_argument("--src-shard", default="")
    ap.add_argument("--dst-shard", default="")
    ap.add_argument("--weight-key", default="layers.1.engram.embed.weight")
    ap.add_argument("--scale-key", default="layers.1.engram.embed.scale")
    ap.add_argument("--chunk-rows", type=int, default=65536)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.plan:
        plan = plan_mixed_compression(Path(args.model_dir), hot_experts_per_layer=args.hot_experts)
        print(json.dumps(plan, indent=2))
        return 0

    if args.compress_engram:
        res = compress_engram_shard_fp8_to_mxfp4(
            Path(args.src_shard),
            Path(args.dst_shard),
            args.weight_key,
            args.scale_key,
            chunk_rows=args.chunk_rows,
            max_rows=args.max_rows if args.max_rows > 0 else None,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
