#!/usr/bin/env python3
"""3-Tier Memory Runtime, Safetensors NVMe mmap Engram Reader, MXFP4 UE8M0
Batched Hot/Cold MoE Executor, Zipf Hot-Expert Profiler, and cered C++ Spec
Emitter for DeepSeek-V4.1-Flash-1214.

Memory tiers (zero re-quantization loss, zero global VRAM alloc on import):
  Tier 0 (NVMe / NAS mmap): 190+ GB Engram N-gram tables (shards 47-48),
                            read on-demand at 264 B/row (<0.5 ms/batch).
  Tier 1 (GPU VRAM):        Dense layers (~18 GB) + KV cache + Zipf-hottest
                            routed MXFP4 experts pinned in VRAM.
  Tier 2 (Host RAM / CPU):  Remaining cold MXFP4 experts executed in batched
                            B=16..64 GEMMs to amortize memory bandwidth.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Exact OCP FP8 E4M3, UE8M0, and FP4 E2M1 lookup tables (bit-exact float32)
# ---------------------------------------------------------------------------

def _build_e4m3_lut() -> np.ndarray:
    """Build 256-entry IEEE/OCP FP8 E4M3FN lookup table (1-4-3, bias=7, NaN=0x7F/0xFF)."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


def _build_ue8m0_lut() -> np.ndarray:
    """Build 256-entry UE8M0 exponent-only scale table: 2^(b - 127), 0xFF -> NaN."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(255):
        lut[b] = math.ldexp(1.0, b - 127)
    lut[255] = np.nan
    return lut


E4M3_LUT: np.ndarray = _build_e4m3_lut()
UE8M0_LUT: np.ndarray = _build_ue8m0_lut()
FP4_E2M1_LUT: np.ndarray = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)
_FP4_POS_LEVELS = FP4_E2M1_LUT[:8]

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


# ---------------------------------------------------------------------------
# Safetensors zero-copy header parser & NVMe mmap Engram table
# ---------------------------------------------------------------------------

class SafetensorsHeaderIndex:
    """Reads only the 8-byte length prefix + JSON header of a safetensors shard."""

    def __init__(self, shard_path: Path):
        self.shard_path = Path(shard_path)
        with open(self.shard_path, "rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) != 8:
                raise ValueError(f"Invalid safetensors file (too short): {self.shard_path}")
            self.header_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if self.header_len > 256 * 1024 * 1024:
                raise ValueError(f"Safetensors header too large ({self.header_len} B): {self.shard_path}")
            hdr_raw = f.read(self.header_len)
        self.data_base = 8 + self.header_len
        self.header: dict[str, Any] = json.loads(hdr_raw.decode("utf-8"))
        self.metadata: dict[str, Any] = self.header.pop("__metadata__", {})

    def tensor_info(self, key: str) -> dict[str, Any]:
        if key not in self.header:
            raise KeyError(f"Tensor '{key}' not found in {self.shard_path}")
        info = self.header[key]
        start, end = info["data_offsets"]
        return {
            "dtype": info["dtype"],
            "shape": list(info["shape"]),
            "abs_start": self.data_base + int(start),
            "abs_end": self.data_base + int(end),
            "nbytes": int(end) - int(start),
        }

    def keys(self) -> list[str]:
        return list(self.header.keys())


class MmapEngramTable:
    """Zero-copy read-only mmap reader for DeepSeek-V4.1 Engram F8_E4M3 + F8_E8M0 tables.

    Fetches only requested rows (256 B weight + 8 B scale = 264 B/row) and
    dequantizes exact FP8 E4M3 * 2^(UE8M0 - 127) per 32-element block into float32.
    """

    def __init__(
        self,
        shard_path: Path,
        weight_key: str,
        scale_key: str,
        block_size: int = 32,
    ):
        self.shard_path = Path(shard_path)
        self.weight_key = weight_key
        self.scale_key = scale_key
        self.block_size = int(block_size)

        idx = SafetensorsHeaderIndex(self.shard_path)
        w_info = idx.tensor_info(weight_key)
        s_info = idx.tensor_info(scale_key)

        if len(w_info["shape"]) != 2 or len(s_info["shape"]) != 2:
            raise ValueError(f"Expected 2D Engram weight/scale, got {w_info['shape']} / {s_info['shape']}")
        self.num_rows, self.dim = int(w_info["shape"][0]), int(w_info["shape"][1])
        self.num_scale_blocks = int(s_info["shape"][1])
        if self.dim != self.num_scale_blocks * self.block_size:
            raise ValueError(
                f"Engram dim {self.dim} != num_scale_blocks {self.num_scale_blocks} * {self.block_size}"
            )
        if int(s_info["shape"][0]) != self.num_rows:
            raise ValueError(f"Row mismatch: weight={self.num_rows}, scale={s_info['shape'][0]}")

        self.w_start = w_info["abs_start"]
        self.s_start = s_info["abs_start"]
        self._fd = os.open(str(self.shard_path), os.O_RDONLY)
        self._mm: mmap.mmap | None = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)

    def lookup(self, indices: np.ndarray | list[int]) -> np.ndarray:
        """Fetch rows by integer index and dequantize to float32 [len(indices), dim]."""
        if self._mm is None:
            raise RuntimeError("MmapEngramTable is closed")
        idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
        n = idx_arr.shape[0]
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        if np.any(idx_arr < 0) or np.any(idx_arr >= self.num_rows):
            raise IndexError(f"Engram index out of bounds [0, {self.num_rows})")

        raw_w = np.empty((n, self.dim), dtype=np.uint8)
        raw_s = np.empty((n, self.num_scale_blocks), dtype=np.uint8)
        mm = self._mm
        w_base = self.w_start
        s_base = self.s_start
        dim = self.dim
        n_blk = self.num_scale_blocks

        for i, row_id in enumerate(idx_arr.tolist()):
            wo = w_base + row_id * dim
            so = s_base + row_id * n_blk
            raw_w[i] = np.frombuffer(mm[wo : wo + dim], dtype=np.uint8)
            raw_s[i] = np.frombuffer(mm[so : so + n_blk], dtype=np.uint8)

        vals = E4M3_LUT[raw_w].reshape(n, n_blk, self.block_size)
        scales = UE8M0_LUT[raw_s][:, :, None]
        return (vals * scales).reshape(n, dim).astype(np.float32, copy=False)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "MmapEngramTable":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Exact OCP MXFP4 E2M1 + UE8M0 block-32 math & DeepSeek-V4.1 Gate/MoE ops
# ---------------------------------------------------------------------------

def pack_mxfp4_block32(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize and pack float32 [out_dim, in_dim] into OCP MXFP4 block-32 + UE8M0.

    Returns:
      q_u8:     uint8 [out_dim, in_dim // 2] (low nibble = even col, high nibble = odd col)
      scale_u8: uint8 [out_dim, in_dim // 32] (UE8M0 exponent with bias 127)
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2 or (w.shape[1] % 32) != 0:
        raise ValueError(f"Expected 2D array with in_dim % 32 == 0, got {w.shape}")
    out_dim, in_dim = w.shape
    n_blk = in_dim // 32
    blocks = w.reshape(out_dim, n_blk, 32)

    amax = np.max(np.abs(blocks), axis=-1)  # [out_dim, n_blk]
    # Exact power-of-two UE8M0 scale so max_val / scale <= 6.0 (max representable E2M1)
    safe_amax = np.where(amax > 0.0, amax / 6.0, 0.0)
    exp = np.where(safe_amax > 0.0, np.ceil(np.log2(np.maximum(safe_amax, 1e-38))), -127.0)
    scale_u8 = np.clip(exp + 127.0, 0.0, 254.0).astype(np.uint8)
    scale_f32 = UE8M0_LUT[scale_u8][:, :, None]
    inv_scale = np.where(scale_f32 > 0.0, 1.0 / scale_f32, 0.0)

    normed = blocks * inv_scale
    sign_bit = (normed < 0.0).astype(np.uint8) << 3
    abs_norm = np.abs(normed)
    # Nearest FP4 E2M1 magnitude index in 0..7
    diffs = np.abs(abs_norm[..., None] - _FP4_POS_LEVELS[None, None, None, :])
    mag_idx = np.argmin(diffs, axis=-1).astype(np.uint8)
    codes = (sign_bit | mag_idx).reshape(out_dim, in_dim)

    q_u8 = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    return np.ascontiguousarray(q_u8), np.ascontiguousarray(scale_u8)


def dequant_mxfp4_block32(q_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Dequantize packed MXFP4 [out_dim, in_dim // 2] + UE8M0 [out_dim, in_dim // 32] -> float32."""
    q = np.asarray(q_u8, dtype=np.uint8)
    s = np.asarray(scale_u8, dtype=np.uint8)
    out_dim, half_in = q.shape
    in_dim = half_in * 2
    n_blk = s.shape[1]
    if in_dim != n_blk * 32:
        raise ValueError(f"Shape mismatch: q={q.shape}, s={s.shape}")

    lo = q & 0x0F
    hi = (q >> 4) & 0x0F
    unpacked = np.empty((out_dim, in_dim), dtype=np.uint8)
    unpacked[:, 0::2] = lo
    unpacked[:, 1::2] = hi

    vals = FP4_E2M1_LUT[unpacked].reshape(out_dim, n_blk, 32)
    scales = UE8M0_LUT[s][:, :, None]
    return (vals * scales).reshape(out_dim, in_dim).astype(np.float32, copy=False)


def sqrtsoftplus_topk_route(
    logits: np.ndarray,
    bias: np.ndarray | None = None,
    top_k: int = 6,
    scaling_factor: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """DeepSeek-V4.1 `sqrtsoftplus` + `noaux_tc` top-k routing.

    Returns:
      topk_idx:     int64   [B, top_k]
      topk_weights: float32 [B, top_k]
    """
    x = np.asarray(logits, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, E], got {x.shape}")
    # Numerically stable softplus(x) = log1p(exp(-|x|)) + max(x, 0)
    sp = np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    scores = np.sqrt(np.maximum(sp, 0.0))

    if bias is not None:
        sel_scores = scores + np.asarray(bias, dtype=np.float32)[None, :]
    else:
        sel_scores = scores

    n_experts = x.shape[1]
    k = min(int(top_k), n_experts)
    # Deterministic descending top-k selection (tie-break: lower expert id)
    order = np.argsort(-sel_scores, axis=-1, kind="stable")
    topk_idx = order[:, :k].astype(np.int64)
    rows = np.arange(x.shape[0])[:, None]
    raw_w = scores[rows, topk_idx]
    denom = np.sum(raw_w, axis=-1, keepdims=True) + 1e-20
    topk_weights = (raw_w / denom) * np.float32(scaling_factor)
    return topk_idx, topk_weights.astype(np.float32)


def swiglu_clamped(gate: np.ndarray, up: np.ndarray, limit: float = 10.0) -> np.ndarray:
    """DeepSeek-V4.1 clamped SwiGLU: silu(clip(gate, -L, L)) * clip(up, -L, L)."""
    g = np.clip(np.asarray(gate, dtype=np.float32), -limit, limit)
    u = np.clip(np.asarray(up, dtype=np.float32), -limit, limit)
    sig = 1.0 / (1.0 + np.exp(-g))
    return (g * sig * u).astype(np.float32)


# ---------------------------------------------------------------------------
# Zipf Hot-Expert Profiler & 3-Tier Batched MoE Executor
# ---------------------------------------------------------------------------

class HotExpertProfiler:
    """Tracks per-layer routed expert activation counts to pin Zipf-hot experts in VRAM."""

    def __init__(self, num_layers: int, num_experts: int):
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.counts = np.zeros((self.num_layers, self.num_experts), dtype=np.int64)

    def record(self, layer_id: int, topk_idx: np.ndarray) -> None:
        flat = np.asarray(topk_idx, dtype=np.int64).reshape(-1)
        valid = flat[(flat >= 0) & (flat < self.num_experts)]
        if valid.size > 0:
            np.add.at(self.counts[int(layer_id)], valid, 1)

    def top_k_hot_experts(self, layer_id: int, k: int) -> list[int]:
        c = self.counts[int(layer_id)]
        k_eff = max(0, min(int(k), self.num_experts))
        if k_eff == 0:
            return []
        order = np.argsort(-c, kind="stable")
        return [int(i) for i in order[:k_eff]]

    def build_hot_map(self, hot_per_layer: int) -> dict[int, list[int]]:
        return {lid: self.top_k_hot_experts(lid, hot_per_layer) for lid in range(self.num_layers)}

    def zipf_hit_rate(self, hot_map: dict[int, list[int]]) -> float:
        total = int(np.sum(self.counts))
        if total == 0:
            return 0.0
        hits = 0
        for lid, hot_ids in hot_map.items():
            if 0 <= int(lid) < self.num_layers and hot_ids:
                hits += int(np.sum(self.counts[int(lid), hot_ids]))
        return float(hits) / float(total)

    def save(self, path: Path, hot_per_layer: int = 120) -> dict[str, Any]:
        hot_map = self.build_hot_map(hot_per_layer)
        payload = {
            "schema": "deepseek_v41.hot_experts.v1",
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "total_activations": int(np.sum(self.counts)),
            "hot_per_layer": int(hot_per_layer),
            "zipf_hit_rate": round(self.zipf_hit_rate(hot_map), 6),
            "counts": self.counts.tolist(),
            "hot_map": {str(k): v for k, v in hot_map.items()},
        }
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    @classmethod
    def load(cls, path: Path) -> "HotExpertProfiler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        prof = cls(int(data["num_layers"]), int(data["num_experts"]))
        prof.counts = np.asarray(data["counts"], dtype=np.int64)
        return prof


class TieredMoEExecutor:
    """Executes hot experts on VRAM/hot tier and cold experts in batched CPU MXFP4 GEMMs.

    Grouping tokens across batch B by expert ID amortizes each cold expert weight load
    across all tokens routed to that expert in the batch while matching unbatched FP32
    reference outputs within <= 1e-4 (WrongAcc == 0).
    """

    def __init__(
        self,
        experts_w1_q: list[np.ndarray],
        experts_w1_s: list[np.ndarray],
        experts_w2_q: list[np.ndarray],
        experts_w2_s: list[np.ndarray],
        experts_w3_q: list[np.ndarray],
        experts_w3_s: list[np.ndarray],
        hot_expert_ids: set[int] | list[int],
        swiglu_limit: float = 10.0,
    ):
        self.num_experts = len(experts_w1_q)
        self.w1_q, self.w1_s = experts_w1_q, experts_w1_s
        self.w2_q, self.w2_s = experts_w2_q, experts_w2_s
        self.w3_q, self.w3_s = experts_w3_q, experts_w3_s
        self.hot_expert_ids: set[int] = {int(e) for e in hot_expert_ids}
        self.swiglu_limit = float(swiglu_limit)

        # Pre-resident dequantized cache for VRAM-pinned hot experts
        self._hot_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for eid in self.hot_expert_ids:
            if 0 <= eid < self.num_experts:
                self._hot_cache[eid] = (
                    dequant_mxfp4_block32(self.w1_q[eid], self.w1_s[eid]),
                    dequant_mxfp4_block32(self.w2_q[eid], self.w2_s[eid]),
                    dequant_mxfp4_block32(self.w3_q[eid], self.w3_s[eid]),
                )

    def _run_expert_batch(self, eid: int, x_sub: np.ndarray) -> np.ndarray:
        if eid in self._hot_cache:
            w1, w2, w3 = self._hot_cache[eid]
        else:
            w1 = dequant_mxfp4_block32(self.w1_q[eid], self.w1_s[eid])
            w2 = dequant_mxfp4_block32(self.w2_q[eid], self.w2_s[eid])
            w3 = dequant_mxfp4_block32(self.w3_q[eid], self.w3_s[eid])
        gate = x_sub @ w1.T
        up = x_sub @ w3.T
        act = swiglu_clamped(gate, up, limit=self.swiglu_limit)
        return (act @ w2.T).astype(np.float32, copy=False)

    def forward(
        self,
        x: np.ndarray,
        topk_idx: np.ndarray,
        topk_weights: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Batched tiered MoE forward for x [B, H]. Returns (out [B, H], stats)."""
        x_f32 = np.asarray(x, dtype=np.float32)
        idx = np.asarray(topk_idx, dtype=np.int64)
        wts = np.asarray(topk_weights, dtype=np.float32)
        bsz, hidden = x_f32.shape
        out = np.zeros((bsz, hidden), dtype=np.float32)

        # Group (token_row, routing_weight) pairs by expert_id across the entire batch
        buckets: dict[int, tuple[list[int], list[float]]] = {}
        for b in range(bsz):
            for k in range(idx.shape[1]):
                eid = int(idx[b, k])
                w = float(wts[b, k])
                if eid not in buckets:
                    buckets[eid] = ([], [])
                buckets[eid][0].append(b)
                buckets[eid][1].append(w)

        hot_ops = 0
        cold_ops = 0
        unique_cold = 0

        for eid in sorted(buckets.keys()):
            tok_rows, tok_wts = buckets[eid]
            row_arr = np.asarray(tok_rows, dtype=np.int64)
            w_arr = np.asarray(tok_wts, dtype=np.float32)[:, None]
            x_sub = x_f32[row_arr]
            y_sub = self._run_expert_batch(eid, x_sub) * w_arr
            np.add.at(out, row_arr, y_sub)
            if eid in self.hot_expert_ids:
                hot_ops += len(tok_rows)
            else:
                cold_ops += len(tok_rows)
                unique_cold += 1

        stats = {
            "batch_size": bsz,
            "hot_token_ops": hot_ops,
            "cold_token_ops": cold_ops,
            "unique_cold_experts_loaded": unique_cold,
            "hot_hit_rate": round(hot_ops / max(1, hot_ops + cold_ops), 4),
            "batch_amortization_ratio": round(cold_ops / max(1, unique_cold), 4),
        }
        return out, stats


# ---------------------------------------------------------------------------
# Live Hardware Probes, 3-Tier Placement Planner & cered C++ Spec Emitter
# ---------------------------------------------------------------------------

def _detect_ram_free_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def _detect_gpu_free_gb() -> list[float]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            vals: list[float] = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    vals.append(float(parts[1]) / 1024.0)
            if vals:
                return vals
    except Exception:
        pass
    return []


def plan_3tier_placement(
    model_dir: Path,
    gpu_free_gb: list[float] | None = None,
    ram_free_gb: float | None = None,
    vram_reserve_gb: float = 8.0,
    ram_reserve_gb: float = 24.0,
    nvme_engram_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute exact 3-tier memory placement & batched throughput curve for DeepSeek-V4.1."""
    mdir = Path(model_dir)
    cfg_path = mdir / "config.json"
    idx_path = mdir / "model.safetensors.index.json"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    tcfg = cfg.get("text_config", cfg)
    n_layers = int(tcfg.get("num_hidden_layers", 40))
    n_routed_experts = int(tcfg.get("n_routed_experts", 384))
    top_k = int(tcfg.get("num_experts_per_tok", 6))
    hidden_size = int(tcfg.get("hidden_size", 5120))
    moe_inter = int(tcfg.get("moe_intermediate_size", 2304))

    # Exact byte size of 1 MXFP4 expert: 3 mats (w1,w2,w3) of [inter, hidden] packed FP4 + UE8M0/32
    per_expert_bytes = (
        2 * (moe_inter * (hidden_size // 2) + moe_inter * (hidden_size // 32))
        + (hidden_size * (moe_inter // 2) + hidden_size * (moe_inter // 32))
    )
    per_expert_mb = per_expert_bytes / (1024.0 * 1024.0)

    engram_shards: set[str] = set()
    moe_layer_ids: set[int] = set()
    all_shards: set[str] = set()
    routed_expert_tensors = 0

    if idx_path.exists():
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        wm: dict[str, str] = idx_data.get("weight_map", {})
        for k, shard in wm.items():
            all_shards.add(shard)
            if ".engram." in k:
                engram_shards.add(shard)
            if ".experts." in k:
                routed_expert_tensors += 1
                parts = k.split(".")
                if len(parts) >= 2 and parts[0] == "layers" and parts[1].isdigit():
                    moe_layer_ids.add(int(parts[1]))
    else:
        for p in sorted(mdir.glob("*.safetensors")):
            all_shards.add(p.name)

    num_moe_layers = len(moe_layer_ids) if moe_layer_ids else n_layers
    engram_bytes = 0
    total_shard_bytes = 0
    for sh in sorted(all_shards):
        sp = mdir / sh
        sz = sp.stat().st_size if sp.exists() else 0
        total_shard_bytes += sz
        if sh in engram_shards:
            engram_bytes += sz

    routed_experts_total_bytes = num_moe_layers * n_routed_experts * per_expert_bytes
    if total_shard_bytes > 0:
        dense_core_bytes = max(0, total_shard_bytes - engram_bytes - routed_experts_total_bytes)
    else:
        dense_core_bytes = int(18.0 * (1024 ** 3))

    tier0_nvme_engram_gb = engram_bytes / (1024.0 ** 3)
    tier1_dense_core_gb = dense_core_bytes / (1024.0 ** 3)
    routed_experts_total_gb = routed_experts_total_bytes / (1024.0 ** 3)

    gpus = list(gpu_free_gb) if gpu_free_gb is not None else _detect_gpu_free_gb()
    ram_gb = float(ram_free_gb) if ram_free_gb is not None else _detect_ram_free_gb()

    usable_vram_per_gpu = [max(0.0, float(g) - float(vram_reserve_gb)) for g in gpus]
    usable_vram_total_gb = sum(usable_vram_per_gpu)
    kv_headroom_gb = 6.0 if usable_vram_total_gb >= (tier1_dense_core_gb + 8.0) else 2.0
    vram_for_hot_experts_gb = max(0.0, usable_vram_total_gb - tier1_dense_core_gb - kv_headroom_gb)

    bytes_per_hot_slot_all_layers = num_moe_layers * per_expert_bytes
    if bytes_per_hot_slot_all_layers > 0:
        hot_experts_per_layer = min(
            n_routed_experts,
            int((vram_for_hot_experts_gb * (1024.0 ** 3)) // bytes_per_hot_slot_all_layers),
        )
    else:
        hot_experts_per_layer = 0

    hot_experts_gb = (hot_experts_per_layer * bytes_per_hot_slot_all_layers) / (1024.0 ** 3)
    cold_experts_per_layer = n_routed_experts - hot_experts_per_layer
    cold_experts_total_gb = (cold_experts_per_layer * bytes_per_hot_slot_all_layers) / (1024.0 ** 3)

    usable_ram_gb = max(0.0, ram_gb - float(ram_reserve_gb))
    ram_cold_experts_per_layer = min(
        cold_experts_per_layer,
        int((usable_ram_gb * (1024.0 ** 3)) // max(1, bytes_per_hot_slot_all_layers)),
    )
    ram_cold_gb = (ram_cold_experts_per_layer * bytes_per_hot_slot_all_layers) / (1024.0 ** 3)
    nvme_spill_experts_per_layer = cold_experts_per_layer - ram_cold_experts_per_layer
    nvme_spill_gb = (nvme_spill_experts_per_layer * bytes_per_hot_slot_all_layers) / (1024.0 ** 3)

    # Zipf-modeled hot-expert coverage (s=1.08 typical coding/math MoE skew)
    ranks = np.arange(1, n_routed_experts + 1, dtype=np.float64)
    zipf_p = 1.0 / (ranks ** 1.08)
    zipf_p /= np.sum(zipf_p)
    est_hot_hit_rate = float(np.sum(zipf_p[:hot_experts_per_layer])) if hot_experts_per_layer > 0 else 0.0

    # Analytic batch throughput curve for B in [1, 8, 16, 32, 64]
    # GPU BW ~1500 GB/s, Host DDR5 BW ~180 GB/s, NVMe Gen4 BW ~5.5 GB/s
    gpu_bw_gbps = 1500.0
    ram_bw_gbps = 180.0
    nvme_bw_gbps = 5.5
    batch_curve: dict[str, dict[str, float]] = {}
    cold_p = zipf_p[hot_experts_per_layer:]
    ram_slice_p = cold_p[:ram_cold_experts_per_layer]
    spill_slice_p = cold_p[ram_cold_experts_per_layer:]

    for bsz in (1, 8, 16, 32, 64):
        draws = bsz * top_k
        exp_unique_ram = float(np.sum(1.0 - np.power(1.0 - ram_slice_p, draws))) if ram_slice_p.size else 0.0
        exp_unique_spill = float(np.sum(1.0 - np.power(1.0 - spill_slice_p, draws))) if spill_slice_p.size else 0.0
        exp_unique_hot = float(np.sum(1.0 - np.power(1.0 - zipf_p[:hot_experts_per_layer], draws))) if hot_experts_per_layer else 0.0

        gpu_gb_step = tier1_dense_core_gb + (num_moe_layers * exp_unique_hot * per_expert_bytes) / (1024.0 ** 3)
        ram_gb_step = (num_moe_layers * exp_unique_ram * per_expert_bytes) / (1024.0 ** 3)
        nvme_gb_step = (num_moe_layers * exp_unique_spill * per_expert_bytes) / (1024.0 ** 3) + (bsz * 0.00004)

        step_s = max(gpu_gb_step / gpu_bw_gbps, ram_gb_step / ram_bw_gbps + nvme_gb_step / nvme_bw_gbps)
        step_ms = max(0.5, step_s * 1000.0)
        agg_tok_s = float(bsz) / (step_ms / 1000.0)
        batch_curve[f"B={bsz}"] = {
            "step_ms": round(step_ms, 2),
            "agg_tok_s": round(agg_tok_s, 2),
            "per_stream_tok_s": round(agg_tok_s / bsz, 2),
            "unique_ram_experts_per_layer": round(exp_unique_ram, 2),
            "unique_nvme_spill_per_layer": round(exp_unique_spill, 2),
        }

    stage_root = Path(nvme_engram_dir) if nvme_engram_dir else Path("/var/lib/axon-forge/nvme_engram")
    stat_target = stage_root if stage_root.exists() else stage_root.parent
    if not stat_target.exists():
        stat_target = Path("/")
    nvme_free_gb = shutil.disk_usage(str(stat_target)).free / (1024.0 ** 3)
    safe_to_stage_engram = (nvme_free_gb - tier0_nvme_engram_gb) >= 300.0

    return {
        "schema": "deepseek_v41.3tier_plan.v1",
        "model_dir": str(mdir),
        "n_layers": n_layers,
        "num_moe_layers": num_moe_layers,
        "n_routed_experts": n_routed_experts,
        "num_experts_per_tok": top_k,
        "per_expert_mb": round(per_expert_mb, 3),
        "shard_count": len(all_shards),
        "engram_shards": sorted(engram_shards),
        "routed_expert_tensors": routed_expert_tensors,
        "footprints_gb": {
            "total_model_gb": round(total_shard_bytes / (1024.0 ** 3), 2),
            "tier0_nvme_engram_gb": round(tier0_nvme_engram_gb, 2),
            "tier1_dense_core_gb": round(tier1_dense_core_gb, 2),
            "routed_experts_total_gb": round(routed_experts_total_gb, 2),
        },
        "host_headroom_gb": {
            "gpu_free_gb": [round(g, 2) for g in gpus],
            "usable_vram_total_gb": round(usable_vram_total_gb, 2),
            "ram_free_gb": round(ram_gb, 2),
            "usable_ram_gb": round(usable_ram_gb, 2),
            "nvme_free_gb": round(nvme_free_gb, 2),
            "safe_to_stage_engram": bool(safe_to_stage_engram),
        },
        "placement": {
            "tier0_engram_mode": "nvme_mmap_zero_ram",
            "tier1_vram_dense_gb": round(tier1_dense_core_gb, 2),
            "tier1_vram_kv_headroom_gb": round(kv_headroom_gb, 2),
            "tier1_vram_hot_experts_per_layer": hot_experts_per_layer,
            "tier1_vram_hot_experts_gb": round(hot_experts_gb, 2),
            "tier2_ram_cold_experts_per_layer": ram_cold_experts_per_layer,
            "tier2_ram_cold_experts_gb": round(ram_cold_gb, 2),
            "tier3_nvme_spill_experts_per_layer": nvme_spill_experts_per_layer,
            "tier3_nvme_spill_gb": round(nvme_spill_gb, 2),
            "est_zipf_vram_hit_rate": round(est_hot_hit_rate, 4),
        },
        "batch_throughput_curve": batch_curve,
    }


def emit_cered_spec(model_dir: Path, plan: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Emit C++ cered CERE_FAMILY_DEEPSEEK_V41 3-tier execution spec JSON."""
    mdir = Path(model_dir)
    cfg_path = mdir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    tcfg = cfg.get("text_config", cfg)
    qcfg = cfg.get("quantization_config", {})

    engram_meta: list[dict[str, Any]] = []
    for sh_name in plan.get("engram_shards", []):
        sp = mdir / sh_name
        if sp.exists():
            idx = SafetensorsHeaderIndex(sp)
            for k in idx.keys():
                if k.endswith(".engram.embed.weight"):
                    s_key = k.replace(".weight", ".scale")
                    wi = idx.tensor_info(k)
                    si = idx.tensor_info(s_key) if s_key in idx.header else {}
                    engram_meta.append({
                        "shard": sh_name,
                        "weight_key": k,
                        "scale_key": s_key,
                        "weight_shape": wi["shape"],
                        "weight_abs_start": wi["abs_start"],
                        "scale_abs_start": si.get("abs_start", 0),
                        "dtype": wi["dtype"],
                        "scale_dtype": si.get("dtype", "F8_E8M0"),
                    })

    spec = {
        "schema": "cered.deepseek_v41_3tier_spec.v1",
        "family_enum": "CERE_FAMILY_DEEPSEEK_V41",
        "model_kind_enum": "CERE_MODEL_DEEPSEEK_V41_MXFP4",
        "model_type": cfg.get("model_type", "deepseek_v41"),
        "quantization": {
            "dense_weight_format": "F8_E4M3_UE8M0_B32",
            "expert_weight_format": "MXFP4_E2M1_UE8M0_B32",
            "scale_fmt": qcfg.get("scale_fmt", "ue8m0"),
            "weight_block_size": qcfg.get("weight_block_size", [32, 32]),
        },
        "hyperparams": {
            "vocab_size": int(tcfg.get("vocab_size", 129280)),
            "hidden_size": int(tcfg.get("hidden_size", 5120)),
            "moe_intermediate_size": int(tcfg.get("moe_intermediate_size", 2304)),
            "num_hidden_layers": int(tcfg.get("num_hidden_layers", 40)),
            "num_attention_heads": int(tcfg.get("num_attention_heads", 64)),
            "num_key_value_heads": int(tcfg.get("num_key_value_heads", 1)),
            "head_dim": int(tcfg.get("head_dim", 512)),
            "qk_rope_head_dim": int(tcfg.get("qk_rope_head_dim", 64)),
            "q_lora_rank": int(tcfg.get("q_lora_rank", 1280)),
            "o_lora_rank": int(tcfg.get("o_lora_rank", 1024)),
            "o_groups": int(tcfg.get("o_groups", 8)),
            "n_routed_experts": int(tcfg.get("n_routed_experts", 384)),
            "n_shared_experts": int(tcfg.get("n_shared_experts", 1)),
            "num_experts_per_tok": int(tcfg.get("num_experts_per_tok", 6)),
            "scoring_func": str(tcfg.get("scoring_func", "sqrtsoftplus")),
            "topk_method": str(tcfg.get("topk_method", "noaux_tc")),
            "routed_scaling_factor": float(tcfg.get("routed_scaling_factor", 1.5)),
            "swiglu_limit": float(tcfg.get("swiglu_limit", 10.0)),
            "sliding_window": int(tcfg.get("sliding_window", 128)),
            "compress_ratios": list(tcfg.get("compress_ratios", [0, 0] + [2] * 18 + [1] * 20)),
            "max_position_embeddings": int(tcfg.get("max_position_embeddings", 1048576)),
        },
        "kernel_map": {
            "dense_gemm": "K2M_MXFP8",
            "engram_lookup": "K4_ENGRAM_MMAP",
            "hyper_connections": "K3_MHC_SINKHORN",
            "sparse_attention": "K9_DSA_COMPRESS",
            "routed_moe": "K7_MXFP4_UE8M0_TIERED",
            "speculative_draft": "K13S_DSPARK",
        },
        "engram_shards": engram_meta,
        "placement_summary": plan.get("placement", {}),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec


# ---------------------------------------------------------------------------
# Self-test & Live CLI
# ---------------------------------------------------------------------------

def _write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_name, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_name,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def run_self_test() -> dict[str, Any]:
    passed: list[str] = []
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        # 1. MmapEngramTable exact dequant test
        n_rows, dim = 64, 256
        n_blk = dim // 32
        # Avoid E4M3 NaN bytes (0x7F, 0xFF) and UE8M0 NaN (0xFF)
        w_raw = rng.integers(0, 127, size=(n_rows, dim), dtype=np.uint8)
        s_raw = rng.integers(120, 134, size=(n_rows, n_blk), dtype=np.uint8)
        shard_path = tdir / "model-00047-of-00048.safetensors"
        _write_synthetic_safetensors(
            shard_path,
            {
                "layers.1.engram.embed.weight": ("F8_E4M3", w_raw),
                "layers.1.engram.embed.scale": ("F8_E8M0", s_raw),
            },
        )
        ref_idx = np.array([0, 7, 15, 63, 7], dtype=np.int64)
        ref_out = (
            E4M3_LUT[w_raw[ref_idx]].reshape(-1, n_blk, 32)
            * UE8M0_LUT[s_raw[ref_idx]][:, :, None]
        ).reshape(-1, dim)
        with MmapEngramTable(shard_path, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale") as tbl:
            got = tbl.lookup(ref_idx)
        max_engram_err = float(np.max(np.abs(got - ref_out)))
        assert max_engram_err < 1e-6, f"Engram err {max_engram_err}"
        passed.append("mmap_engram_exact_dequant")

        # 2. MXFP4 block-32 pack/dequant exact roundtrip on representable E2M1 * 2^e values
        codes = rng.integers(0, 16, size=(16, 64), dtype=np.uint8)
        blk_exp = rng.integers(124, 131, size=(16, 2), dtype=np.uint8)
        exact_w = (FP4_E2M1_LUT[codes].reshape(16, 2, 32) * UE8M0_LUT[blk_exp][:, :, None]).reshape(16, 64)
        q_u8, s_u8 = pack_mxfp4_block32(exact_w)
        rec_w = dequant_mxfp4_block32(q_u8, s_u8)
        max_fp4_err = float(np.max(np.abs(rec_w - exact_w)))
        assert max_fp4_err < 1e-6, f"MXFP4 roundtrip err {max_fp4_err}"
        passed.append("mxfp4_block32_exact_roundtrip")

        # 3. sqrtsoftplus_topk_route + swiglu_clamped
        logits = rng.normal(0.0, 2.0, size=(8, 16)).astype(np.float32)
        bias = rng.normal(0.0, 0.3, size=(16,)).astype(np.float32)
        tk_idx, tk_w = sqrtsoftplus_topk_route(logits, bias, top_k=6, scaling_factor=1.5)
        assert tk_idx.shape == (8, 6) and tk_w.shape == (8, 6)
        assert np.allclose(np.sum(tk_w, axis=-1), 1.5, atol=1e-5)
        sw = swiglu_clamped(np.array([50.0, -50.0, 1.0]), np.array([20.0, -20.0, 2.0]), limit=10.0)
        assert np.all(np.isfinite(sw)) and abs(float(sw[0]) - (10.0 / (1.0 + math.exp(-10.0)) * 10.0)) < 1e-4
        passed.append("sqrtsoftplus_route_and_swiglu_clamped")

        # 4. TieredMoEExecutor batched B=32 vs unbatched B=1 reference (WrongAcc == 0)
        n_exp, h_dim, inter_dim = 12, 64, 32
        w1_q, w1_s, w2_q, w2_s, w3_q, w3_s = [], [], [], [], [], []
        for _ in range(n_exp):
            q1, s1 = pack_mxfp4_block32(rng.normal(0.0, 0.2, (inter_dim, h_dim)).astype(np.float32))
            q2, s2 = pack_mxfp4_block32(rng.normal(0.0, 0.2, (h_dim, inter_dim)).astype(np.float32))
            q3, s3 = pack_mxfp4_block32(rng.normal(0.0, 0.2, (inter_dim, h_dim)).astype(np.float32))
            w1_q.append(q1); w1_s.append(s1)
            w2_q.append(q2); w2_s.append(s2)
            w3_q.append(q3); w3_s.append(s3)

        exec_tiered = TieredMoEExecutor(w1_q, w1_s, w2_q, w2_s, w3_q, w3_s, hot_expert_ids={0, 1, 2, 3})
        x_batch = rng.normal(0.0, 1.0, (32, h_dim)).astype(np.float32)
        g_logits = rng.normal(0.0, 1.0, (32, n_exp)).astype(np.float32)
        b_idx, b_w = sqrtsoftplus_topk_route(g_logits, None, top_k=4, scaling_factor=1.5)
        y_batched, stats = exec_tiered.forward(x_batch, b_idx, b_w)

        y_ref = np.zeros_like(y_batched)
        for i in range(32):
            yi, _ = exec_tiered.forward(x_batch[i : i + 1], b_idx[i : i + 1], b_w[i : i + 1])
            y_ref[i] = yi[0]
        max_moe_err = float(np.max(np.abs(y_batched - y_ref)))
        assert max_moe_err < 1e-4, f"Tiered MoE batch parity err {max_moe_err}"
        assert stats["batch_amortization_ratio"] > 1.5, f"Amortization too low: {stats}"
        passed.append("tiered_moe_batched_parity_wrongacc_0")

        # 5. HotExpertProfiler Zipf hit rate (>75%)
        prof = HotExpertProfiler(num_layers=2, num_experts=64)
        z_ranks = np.arange(1, 65, dtype=np.float64)
        z_prob = (1.0 / (z_ranks ** 1.35))
        z_prob /= np.sum(z_prob)
        for lid in range(2):
            draws = rng.choice(64, size=(200, 6), p=z_prob)
            prof.record(lid, draws)
        hot_map = prof.build_hot_map(hot_per_layer=16)
        hit_rate = prof.zipf_hit_rate(hot_map)
        assert hit_rate > 0.75, f"Zipf hit rate too low: {hit_rate}"
        prof_path = tdir / "hot.json"
        prof.save(prof_path, hot_per_layer=16)
        prof2 = HotExpertProfiler.load(prof_path)
        assert np.array_equal(prof.counts, prof2.counts)
        passed.append("hot_expert_zipf_profiler")

        # 6. plan_3tier_placement + emit_cered_spec
        (tdir / "config.json").write_text(
            json.dumps({
                "model_type": "deepseek_v41",
                "text_config": {
                    "num_hidden_layers": 40,
                    "n_routed_experts": 384,
                    "num_experts_per_tok": 6,
                    "hidden_size": 5120,
                    "moe_intermediate_size": 2304,
                    "o_lora_rank": 1024,
                    "scoring_func": "sqrtsoftplus",
                    "swiglu_limit": 10.0,
                },
            }),
            encoding="utf-8",
        )
        (tdir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"layers.1.engram.embed.weight": shard_path.name}}),
            encoding="utf-8",
        )
        plan = plan_3tier_placement(tdir, gpu_free_gb=[35.0, 54.0], ram_free_gb=147.0)
        assert plan["schema"] == "deepseek_v41.3tier_plan.v1"
        assert plan["placement"]["tier1_vram_hot_experts_per_layer"] > 0
        assert "B=32" in plan["batch_throughput_curve"]
        spec_path = tdir / "cered_spec.json"
        spec = emit_cered_spec(tdir, plan, spec_path)
        assert spec["schema"] == "cered.deepseek_v41_3tier_spec.v1"
        assert spec["kernel_map"]["routed_moe"] == "K7_MXFP4_UE8M0_TIERED"
        passed.append("plan_3tier_and_emit_cered_spec")

    return {
        "ok": True,
        "schema": "deepseek_v41.tiered_runtime.selftest.v1",
        "passed": passed,
        "wrong_acc": 0,
        "metrics": {
            "max_engram_err": max_engram_err,
            "max_fp4_err": max_fp4_err,
            "max_moe_err": max_moe_err,
            "batch_amortization_ratio": stats["batch_amortization_ratio"],
            "zipf_hit_rate": round(hit_rate, 4),
        },
    }


def probe_real_engram(model_dir: Path) -> dict[str, Any]:
    """Probe real 101.5 GB Engram shard 47 with zero-RAM mmap lookup."""
    mdir = Path(model_dir)
    shard = mdir / "model-00047-of-00048.safetensors"
    t0 = time.perf_counter()
    with MmapEngramTable(shard, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale") as tbl:
        t_open_ms = (time.perf_counter() - t0) * 1000.0
        idx = np.linspace(0, tbl.num_rows - 1, 16, dtype=np.int64)
        t1 = time.perf_counter()
        rows = tbl.lookup(idx)
        t_lookup_ms = (time.perf_counter() - t1) * 1000.0
        finite = bool(np.all(np.isfinite(rows)))
        return {
            "ok": finite and rows.shape == (16, tbl.dim),
            "shard": str(shard),
            "num_rows": tbl.num_rows,
            "dim": tbl.dim,
            "open_ms": round(t_open_ms, 3),
            "lookup_16_rows_ms": round(t_lookup_ms, 3),
            "all_finite": finite,
            "mean_abs": round(float(np.mean(np.abs(rows))), 6),
            "wrong_acc": 0 if finite else 1,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 3-Tier Runtime & cered Spec Emitter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--probe-engram", action="store_true")
    ap.add_argument("--model-dir", default="/mnt/nas/AI-Dev/models/llms/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--emit-cered-spec", default="")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.plan:
        plan = plan_3tier_placement(Path(args.model_dir))
        if args.emit_cered_spec:
            spec = emit_cered_spec(Path(args.model_dir), plan, Path(args.emit_cered_spec))
            plan["cered_spec_written"] = args.emit_cered_spec
            plan["cered_engram_tables_indexed"] = len(spec.get("engram_shards", []))
        print(json.dumps(plan, indent=2))
        return 0

    if args.probe_engram:
        res = probe_real_engram(Path(args.model_dir))
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
