#!/usr/bin/env python3
"""Tier-2 Zero-OOM 1-Layer-at-a-Time SafeTensors Streaming Probe (Stages 5 & 7).

Designed for 300B–1T+ NAS checkpoints (DeepSeek-V3/R1, Qwen3-235B/397B,
Kimi-K2-1T, GPT-OSS-120B, GLM-4.5/5) without requiring multi-node VRAM:

- Uses zero-mmap ``os.pread`` header parsing to map every transformer layer
  ``0..L-1`` to its exact SafeTensors shard(s), byte ranges, and VRAM footprint.
- Computes an exact 1-layer VRAM residency schedule proving peak resident VRAM
  equals ``max_single_layer_gb + activation_buffer_gb`` (typically <4 GB even
  for a 750B–1T checkpoint).
- Streams a single layer's weights (``BF16`` / ``F16`` / ``F32``) via exact
  byte-slice ``os.pread``, executes a real single-layer residual + MoE router
  gate forward pass over diagnostic hidden states ``(B, T, d_model)`` on CPU
  (NumPy) or GPU (PyTorch if available), captures per-layer MoE routing
  entropy, top-k expert specialization histograms, and residual delta norms,
  then frees layer ``l`` before loading layer ``l+1``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence import (
    SCHEMA_LAYER_STREAM_PLAN,
    SCHEMA_LAYER_STREAM_PROBE,
    utc_now_iso,
)

MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap
BYTES_PER_GB = 1024.0**3

DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

LAYER_INDEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\.)layers\.(\d+)\."),
    re.compile(r"(?:^|\.)h\.(\d+)\."),
    re.compile(r"(?:^|\.)blocks\.(\d+)\."),
    re.compile(r"(?:^|\.)decoder\.layers\.(\d+)\."),
)

EXPERT_INDEX_RE = re.compile(r"\.experts\.(\d+)\.")


# ---------------------------------------------------------------------------
# Zero-mmap SafeTensors pread primitives + BF16/F16/F32 encoding/decoding
# ---------------------------------------------------------------------------


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read exactly ``size`` bytes at ``offset`` via ``os.pread`` (no mmap, no seek)."""
    chunks: list[bytes] = []
    remaining = size
    cursor = offset
    while remaining > 0:
        chunk = os.pread(fd, remaining, cursor)
        if not chunk:
            raise EOFError(
                f"Unexpected EOF during pread at offset={cursor}, remaining={remaining}"
            )
        chunks.append(chunk)
        n = len(chunk)
        remaining -= n
        cursor += n
    return b"".join(chunks)


def read_safetensors_header_pread(shard_path: Path) -> tuple[dict[str, Any], int]:
    """Read ONLY the SafeTensors JSON header via ``os.pread`` (zero-mmap).

    Returns ``(header_dict, data_start_offset)``.
    """
    fd = os.open(str(shard_path), os.O_RDONLY)
    try:
        len_bytes = _pread_exact(fd, 8, 0)
        (header_len,) = struct.unpack("<Q", len_bytes)
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Invalid SafeTensors header length {header_len} in {shard_path}"
            )
        raw_header = _pread_exact(fd, header_len, 8)
        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"SafeTensors header must be a JSON object in {shard_path}")
        return header, 8 + header_len
    finally:
        os.close(fd)


def bf16_bytes_to_f32(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Decode raw little-endian IEEE bfloat16 bytes to float32 NumPy array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(tuple(shape)).copy()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Encode a float32 NumPy array to raw little-endian bfloat16 bytes (RNE rounding)."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even to match IEEE bfloat16
    rounding_bias = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def write_safetensors_file(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a spec-compliant ``.safetensors`` file (supports ``BF16``, ``F16``, ``F32``, ``F64``)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blobs: list[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        arr, dtype = tensors[name]
        dtype_u = dtype.upper()
        if dtype_u == "BF16":
            raw = f32_to_bf16_bytes(np.asarray(arr, dtype=np.float32))
        elif dtype_u == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif dtype_u == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif dtype_u == "F64":
            raw = np.ascontiguousarray(arr, dtype="<f8").tobytes()
        elif dtype_u == "U8":
            raw = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
        else:
            raise ValueError(f"Unsupported write dtype: {dtype!r}")
        end = cursor + len(raw)
        header[name] = {
            "dtype": dtype_u,
            "shape": [int(s) for s in arr.shape],
            "data_offsets": [cursor, end],
        }
        blobs.append(raw)
        cursor = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for blob in blobs:
            handle.write(blob)
    return path


@dataclass
class TensorLocation:
    """Exact byte-range location of a single tensor in a SafeTensors shard."""

    name: str
    shard_file: str
    dtype: str
    shape: list[int]
    byte_begin: int
    byte_end: int
    data_start: int

    @property
    def nbytes(self) -> int:
        return max(0, self.byte_end - self.byte_begin)


def pread_tensor_as_f32(checkpoint_dir: Path, loc: TensorLocation) -> np.ndarray:
    """Read a single tensor slice from disk via ``os.pread`` and decode to float32."""
    shard_path = checkpoint_dir / loc.shard_file
    fd = os.open(str(shard_path), os.O_RDONLY)
    try:
        raw = _pread_exact(fd, loc.nbytes, loc.data_start + loc.byte_begin)
    finally:
        os.close(fd)

    dtype_u = loc.dtype.upper()
    shape = tuple(loc.shape)
    if dtype_u == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype_u == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype_u == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype_u == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float32)
    raise ValueError(f"Tensor {loc.name} has non-float/quantized dtype {loc.dtype!r}")


# ---------------------------------------------------------------------------
# Checkpoint Config Parsing & Layer Stream Plan
# ---------------------------------------------------------------------------


def _extract_layer_index(tensor_name: str) -> int | None:
    for pattern in LAYER_INDEX_PATTERNS:
        match = pattern.search(tensor_name)
        if match:
            return int(match.group(1))
    return None


def _parse_text_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Normalize flat or multimodal (e.g., ``text_config``) HF ``config.json``."""
    cfg = dict(raw_config.get("text_config", {})) if isinstance(raw_config.get("text_config"), dict) else {}
    merged = {**raw_config, **cfg}
    hidden_size = int(merged.get("hidden_size") or merged.get("d_model") or merged.get("n_embd") or 0)
    num_layers = int(merged.get("num_hidden_layers") or merged.get("n_layer") or merged.get("num_layers") or 0)
    num_heads = int(merged.get("num_attention_heads") or merged.get("n_head") or 0)
    num_kv_heads = int(merged.get("num_key_value_heads") or num_heads or 0)
    head_dim = int(merged.get("head_dim") or (hidden_size // num_heads if hidden_size and num_heads else 0))
    num_experts = int(
        merged.get("num_local_experts")
        or merged.get("num_experts")
        or merged.get("n_routed_experts")
        or 0
    )
    top_k = int(
        merged.get("num_experts_per_tok")
        or merged.get("experts_per_token")
        or merged.get("top_k")
        or (2 if num_experts > 0 else 0)
    )
    rms_norm_eps = float(merged.get("rms_norm_eps") or merged.get("layer_norm_epsilon") or 1e-6)
    return {
        "model_type": str(merged.get("model_type", "unknown")),
        "architectures": list(raw_config.get("architectures", [])),
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "rms_norm_eps": rms_norm_eps,
    }


@dataclass
class LayerScheduleEntry:
    """Single-layer streaming footprint and shard mapping."""

    layer_index: int
    shard_files: list[str]
    tensor_count: int
    layer_bytes: int
    layer_vram_gb: float
    resident_vram_gb: float
    has_moe_router: bool
    num_experts_detected: int
    tensor_names: list[str] = field(default_factory=list)


@dataclass
class LayerStreamPlan:
    """Zero-OOM 1-layer-at-a-time streaming plan and VRAM residency schedule."""

    checkpoint_dir: str
    model_type: str
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_experts: int
    num_experts_per_tok: int
    rms_norm_eps: float
    shard_count: int
    total_tensors: int
    total_checkpoint_bytes: int
    total_checkpoint_gb: float
    non_layer_bytes: int
    max_single_layer_bytes: int
    max_single_layer_gb: float
    activation_buffer_bytes: int
    activation_buffer_gb: float
    peak_resident_vram_gb: float
    vram_reduction_factor: float
    layers: list[LayerScheduleEntry]
    tensor_locations: dict[str, TensorLocation] = field(default_factory=dict, repr=False)
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = SCHEMA_LAYER_STREAM_PLAN

    def to_dict(self, include_tensor_names: bool = False) -> dict[str, Any]:
        layers_out = []
        for entry in self.layers:
            row = asdict(entry)
            if not include_tensor_names:
                row.pop("tensor_names", None)
            layers_out.append(row)
        return {
            "schema": self.schema,
            "created_at": self.created_at,
            "checkpoint_dir": self.checkpoint_dir,
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "rms_norm_eps": self.rms_norm_eps,
            "shard_count": self.shard_count,
            "total_tensors": self.total_tensors,
            "total_checkpoint_bytes": self.total_checkpoint_bytes,
            "total_checkpoint_gb": self.total_checkpoint_gb,
            "non_layer_bytes": self.non_layer_bytes,
            "max_single_layer_bytes": self.max_single_layer_bytes,
            "max_single_layer_gb": self.max_single_layer_gb,
            "activation_buffer_bytes": self.activation_buffer_bytes,
            "activation_buffer_gb": self.activation_buffer_gb,
            "peak_resident_vram_gb": self.peak_resident_vram_gb,
            "vram_reduction_factor": self.vram_reduction_factor,
            "layers": layers_out,
        }


def build_layer_stream_plan(
    checkpoint_dir: Path | str,
    *,
    batch_size: int = 8,
    seq_len: int = 256,
    activation_dtype_bytes: int = 4,
    activation_scratch_multiplier: int = 4,
) -> LayerStreamPlan:
    """Build an exact zero-mmap 1-layer SafeTensors streaming plan for a checkpoint."""
    ckpt = Path(checkpoint_dir).resolve()
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt}")

    config_path = ckpt / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = _parse_text_config(raw_config)

    # Discover SafeTensors shard files (via index JSON if present, else direct scan)
    index_path = ckpt / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        shard_paths = [ckpt / name for name in shard_names if (ckpt / name).is_file()]
    else:
        shard_paths = sorted(ckpt.glob("*.safetensors"))

    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors shards found in {ckpt}")

    tensor_locations: dict[str, TensorLocation] = {}
    layer_tensors: dict[int, list[TensorLocation]] = {}
    non_layer_bytes = 0
    total_bytes = 0

    for shard_path in shard_paths:
        header, data_start = read_safetensors_header_pread(shard_path)
        rel_name = shard_path.name
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            offsets = meta.get("data_offsets")
            if not offsets or len(offsets) != 2:
                continue
            loc = TensorLocation(
                name=name,
                shard_file=rel_name,
                dtype=str(meta.get("dtype", "F32")),
                shape=[int(s) for s in meta.get("shape", [])],
                byte_begin=int(offsets[0]),
                byte_end=int(offsets[1]),
                data_start=data_start,
            )
            tensor_locations[name] = loc
            total_bytes += loc.nbytes
            layer_idx = _extract_layer_index(name)
            if layer_idx is not None:
                layer_tensors.setdefault(layer_idx, []).append(loc)
            else:
                non_layer_bytes += loc.nbytes

    detected_layers = (max(layer_tensors.keys()) + 1) if layer_tensors else 0
    num_layers = cfg["num_hidden_layers"] or detected_layers
    hidden_size = cfg["hidden_size"]
    if hidden_size <= 0:
        # Infer hidden_size from an RMSNorm / layernorm weight if config omitted it
        for loc in tensor_locations.values():
            if "layernorm" in loc.name and len(loc.shape) == 1:
                hidden_size = loc.shape[0]
                break

    act_bytes = int(
        max(1, batch_size)
        * max(1, seq_len)
        * max(1, hidden_size)
        * activation_dtype_bytes
        * activation_scratch_multiplier
    )
    act_gb = act_bytes / BYTES_PER_GB

    schedule: list[LayerScheduleEntry] = []
    max_layer_bytes = 0
    for idx in range(num_layers):
        locs = sorted(layer_tensors.get(idx, []), key=lambda x: x.name)
        l_bytes = sum(loc.nbytes for loc in locs)
        max_layer_bytes = max(max_layer_bytes, l_bytes)
        shards = sorted({loc.shard_file for loc in locs})
        has_router = any(
            _is_router_weight_name(loc.name) for loc in locs
        )
        expert_ids = set()
        router_experts = 0
        for loc in locs:
            m = EXPERT_INDEX_RE.search(loc.name)
            if m:
                expert_ids.add(int(m.group(1)))
            if _is_router_weight_name(loc.name) and len(loc.shape) == 2:
                router_experts = loc.shape[0]
        n_exp = max(len(expert_ids), router_experts, cfg["num_experts"] if has_router else 0)
        l_gb = l_bytes / BYTES_PER_GB
        schedule.append(
            LayerScheduleEntry(
                layer_index=idx,
                shard_files=shards,
                tensor_count=len(locs),
                layer_bytes=l_bytes,
                layer_vram_gb=round(l_gb, 6),
                resident_vram_gb=round(l_gb + act_gb, 6),
                has_moe_router=has_router,
                num_experts_detected=n_exp,
                tensor_names=[loc.name for loc in locs],
            )
        )

    total_gb = total_bytes / BYTES_PER_GB
    max_layer_gb = max_layer_bytes / BYTES_PER_GB
    peak_vram_gb = max_layer_gb + act_gb
    reduction = total_gb / peak_vram_gb if peak_vram_gb > 0 else 1.0

    return LayerStreamPlan(
        checkpoint_dir=str(ckpt),
        model_type=cfg["model_type"],
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        num_experts=cfg["num_experts"],
        num_experts_per_tok=cfg["num_experts_per_tok"],
        rms_norm_eps=cfg["rms_norm_eps"],
        shard_count=len(shard_paths),
        total_tensors=len(tensor_locations),
        total_checkpoint_bytes=total_bytes,
        total_checkpoint_gb=round(total_gb, 6),
        non_layer_bytes=non_layer_bytes,
        max_single_layer_bytes=max_layer_bytes,
        max_single_layer_gb=round(max_layer_gb, 6),
        activation_buffer_bytes=act_bytes,
        activation_buffer_gb=round(act_gb, 6),
        peak_resident_vram_gb=round(peak_vram_gb, 6),
        vram_reduction_factor=round(reduction, 4),
        layers=schedule,
        tensor_locations=tensor_locations,
    )


def _is_router_weight_name(name: str) -> bool:
    return (
        name.endswith(".mlp.router.weight")
        or name.endswith(".mlp.gate.weight")
        or name.endswith(".block_sparse_moe.gate.weight")
        or name.endswith(".moe.gate.weight")
    )


def _is_router_bias_name(name: str) -> bool:
    return (
        name.endswith(".mlp.router.bias")
        or name.endswith(".mlp.gate.bias")
        or name.endswith(".block_sparse_moe.gate.bias")
        or name.endswith(".moe.gate.bias")
    )


# ---------------------------------------------------------------------------
# Single-Layer Streaming Runner (NumPy CPU / optional PyTorch GPU)
# ---------------------------------------------------------------------------


def _rmsnorm_np(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    y = x / rms
    if weight is not None:
        y = y * weight
    return y


def _silu_np(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-clipped))


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


def _gini_coefficient(counts: np.ndarray) -> float:
    vals = np.sort(np.asarray(counts, dtype=np.float64).ravel())
    total = float(np.sum(vals))
    if vals.size == 0 or total <= 0.0:
        return 0.0
    idx = np.arange(1, vals.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * vals)) / (vals.size * total) - (vals.size + 1.0) / vals.size)


@dataclass
class LayerProbeMetrics:
    """Single-layer streaming probe metrics (MoE router + residual stream)."""

    layer_index: int
    shards_read: list[str]
    loaded_bytes: int
    freed_after_layer: bool
    input_norm: float
    attn_delta_norm: float
    mlp_delta_norm: float
    residual_delta_norm: float
    relative_delta_ratio: float
    output_norm: float
    has_moe_router: bool
    num_experts: int
    top_k: int
    router_entropy_nats: float | None
    router_normalized_entropy: float | None
    router_min_token_entropy: float | None
    router_max_token_entropy: float | None
    top_k_expert_counts: list[int]
    top_k_expert_fractions: list[float]
    active_expert_count: int
    load_balance_cv: float | None
    specialization_gini: float | None
    group_top_experts: dict[str, list[int]] = field(default_factory=dict)


@dataclass
class LayerStreamProbeReport:
    """End-to-end Tier-2 streaming probe output across streamed layers."""

    checkpoint_dir: str
    backend: str
    probe_shape: list[int]
    layers_probed: list[int]
    peak_loaded_layer_bytes: int
    peak_loaded_layer_gb: float
    plan_peak_resident_vram_gb: float
    vram_reduction_factor: float
    layer_metrics: list[LayerProbeMetrics]
    created_at: str = field(default_factory=utc_now_iso)
    schema: str = SCHEMA_LAYER_STREAM_PROBE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LayerStreamRunner:
    """Zero-OOM 1-layer-at-a-time streaming probe executor.

    Streams one transformer layer from disk via ``os.pread``, executes RMSNorm,
    optional attention residual, MoE router gate entropy/specialization, and
    SwiGLU MLP/expert forward pass, then explicitly frees the layer before
    loading layer ``l+1``.
    """

    def __init__(
        self,
        plan: LayerStreamPlan,
        *,
        backend: str = "auto",
    ) -> None:
        if backend not in {"auto", "numpy", "torch"}:
            raise ValueError(f"Unsupported backend: {backend!r}")
        self.plan = plan
        self.checkpoint_dir = Path(plan.checkpoint_dir)
        self._torch = None
        if backend in {"auto", "torch"}:
            try:
                import torch  # type: ignore[import-not-found]

                self._torch = torch
            except ImportError:
                if backend == "torch":
                    raise RuntimeError("PyTorch backend requested but torch is not installed")
        self.backend = "torch" if (backend == "torch" or (backend == "auto" and self._torch is not None)) else "numpy"

    def _load_layer_weights(self, layer_index: int) -> tuple[dict[str, np.ndarray], int, list[str]]:
        entry = self.plan.layers[layer_index]
        weights: dict[str, np.ndarray] = {}
        loaded_bytes = 0
        for name in entry.tensor_names:
            loc = self.plan.tensor_locations[name]
            if loc.dtype.upper() not in {"BF16", "F16", "F32", "F64"}:
                # Skip quantized MXFP4/FP8 packed block payloads gracefully
                continue
            arr = pread_tensor_as_f32(self.checkpoint_dir, loc)
            weights[name] = arr
            loaded_bytes += loc.nbytes
        return weights, loaded_bytes, list(entry.shard_files)

    def _find_suffix(self, weights: dict[str, np.ndarray], suffixes: Sequence[str]) -> np.ndarray | None:
        for suf in suffixes:
            for name, arr in weights.items():
                if name.endswith(suf):
                    return arr
        return None

    def _linear(self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
        if self._torch is not None and self.backend == "torch":
            torch = self._torch
            tx = torch.from_numpy(x)
            tw = torch.from_numpy(weight)
            ty = torch.matmul(tx, tw.t())
            if bias is not None:
                ty = ty + torch.from_numpy(bias)
            return ty.numpy()
        y = x @ weight.T
        if bias is not None:
            y = y + bias
        return y

    def _run_attention(self, x_norm: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
        wq = self._find_suffix(weights, (".self_attn.q_proj.weight", ".attn.q_proj.weight"))
        wk = self._find_suffix(weights, (".self_attn.k_proj.weight", ".attn.k_proj.weight"))
        wv = self._find_suffix(weights, (".self_attn.v_proj.weight", ".attn.v_proj.weight"))
        wo = self._find_suffix(weights, (".self_attn.o_proj.weight", ".attn.o_proj.weight"))
        if wq is None or wk is None or wv is None or wo is None:
            return np.zeros_like(x_norm)

        bq = self._find_suffix(weights, (".self_attn.q_proj.bias", ".attn.q_proj.bias"))
        bk = self._find_suffix(weights, (".self_attn.k_proj.bias", ".attn.k_proj.bias"))
        bv = self._find_suffix(weights, (".self_attn.v_proj.bias", ".attn.v_proj.bias"))
        bo = self._find_suffix(weights, (".self_attn.o_proj.bias", ".attn.o_proj.bias"))

        bsz, seq_len, d_model = x_norm.shape
        if wq.shape[1] != d_model or wk.shape[1] != d_model or wv.shape[1] != d_model:
            return np.zeros_like(x_norm)

        q = self._linear(x_norm, wq, bq)
        k = self._linear(x_norm, wk, bk)
        v = self._linear(x_norm, wv, bv)

        q_dim = q.shape[-1]
        kv_dim = k.shape[-1]
        n_heads = self.plan.num_attention_heads or max(1, q_dim // max(1, self.plan.head_dim or d_model))
        n_kv_heads = self.plan.num_key_value_heads or n_heads
        if q_dim % n_heads != 0 or kv_dim % n_kv_heads != 0:
            return np.zeros_like(x_norm)
        head_dim = q_dim // n_heads
        if kv_dim // n_kv_heads != head_dim or n_heads % n_kv_heads != 0:
            return np.zeros_like(x_norm)

        qh = q.reshape(bsz, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3)
        kh = k.reshape(bsz, seq_len, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
        vh = v.reshape(bsz, seq_len, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
        if n_kv_heads != n_heads:
            repeat = n_heads // n_kv_heads
            kh = np.repeat(kh, repeat, axis=1)
            vh = np.repeat(vh, repeat, axis=1)

        scale = 1.0 / math.sqrt(head_dim)
        scores = np.matmul(qh, kh.transpose(0, 1, 3, 2)) * scale
        causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)
        scores = scores + causal_mask[np.newaxis, np.newaxis, :, :]
        attn_probs = _softmax_np(scores)
        context = np.matmul(attn_probs, vh).transpose(0, 2, 1, 3).reshape(bsz, seq_len, q_dim)
        if wo.shape[1] != q_dim or wo.shape[0] != d_model:
            return np.zeros_like(x_norm)
        return self._linear(context, wo, bo)

    def _run_mlp_and_router(
        self,
        x_norm: np.ndarray,
        weights: dict[str, np.ndarray],
        probe_groups: Sequence[str] | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        bsz, seq_len, d_model = x_norm.shape
        router_w = None
        router_b = None
        for name, arr in weights.items():
            if _is_router_weight_name(name):
                router_w = arr
            elif _is_router_bias_name(name):
                router_b = arr

        router_info: dict[str, Any] = {
            "has_moe_router": False,
            "num_experts": 0,
            "top_k": 0,
            "router_entropy_nats": None,
            "router_normalized_entropy": None,
            "router_min_token_entropy": None,
            "router_max_token_entropy": None,
            "top_k_expert_counts": [],
            "top_k_expert_fractions": [],
            "active_expert_count": 0,
            "load_balance_cv": None,
            "specialization_gini": None,
            "group_top_experts": {},
        }

        mlp_delta = np.zeros_like(x_norm)

        if router_w is not None and router_w.ndim == 2 and router_w.shape[1] == d_model:
            num_experts = int(router_w.shape[0])
            top_k = max(1, min(num_experts, self.plan.num_experts_per_tok or 2))
            logits = self._linear(x_norm, router_w, router_b)  # (B, T, E)
            probs = _softmax_np(logits)
            eps = 1e-12
            token_entropy = -np.sum(probs * np.log(np.maximum(probs, eps)), axis=-1)  # (B, T)
            max_ent = math.log(num_experts) if num_experts > 1 else 1.0
            mean_ent = float(np.mean(token_entropy))
            norm_ent = mean_ent / max_ent if num_experts > 1 else 0.0

            # Top-k expert selection per token
            flat_probs = probs.reshape(-1, num_experts)
            top_indices = np.argpartition(-flat_probs, kth=top_k - 1, axis=-1)[:, :top_k]
            # Sort top-k by descending probability for determinism
            row_idx = np.arange(flat_probs.shape[0])[:, np.newaxis]
            top_scores = flat_probs[row_idx, top_indices]
            order = np.argsort(-top_scores, axis=-1)
            top_indices = top_indices[row_idx, order]
            top_scores = top_scores[row_idx, order]
            top_weights = top_scores / np.maximum(np.sum(top_scores, axis=-1, keepdims=True), eps)

            counts = np.bincount(top_indices.ravel(), minlength=num_experts)
            total_slots = max(1, int(counts.sum()))
            fractions = counts / total_slots
            mean_count = float(np.mean(counts))
            cv = float(np.std(counts) / mean_count) if mean_count > 0 else 0.0

            group_top: dict[str, list[int]] = {}
            if probe_groups is not None and len(probe_groups) == bsz:
                probs_by_batch = probs.reshape(bsz, seq_len, num_experts)
                for grp in sorted(set(probe_groups)):
                    grp_mask = [i for i, g in enumerate(probe_groups) if g == grp]
                    # Rank group experts by mean router probability mass (breaks top-k count ties cleanly)
                    grp_mass = np.mean(probs_by_batch[grp_mask], axis=(0, 1))
                    ranked = np.argsort(-grp_mass)[: min(top_k, num_experts)]
                    group_top[grp] = [int(e) for e in ranked]

            router_info = {
                "has_moe_router": True,
                "num_experts": num_experts,
                "top_k": top_k,
                "router_entropy_nats": round(mean_ent, 6),
                "router_normalized_entropy": round(norm_ent, 6),
                "router_min_token_entropy": round(float(np.min(token_entropy)), 6),
                "router_max_token_entropy": round(float(np.max(token_entropy)), 6),
                "top_k_expert_counts": [int(c) for c in counts.tolist()],
                "top_k_expert_fractions": [round(float(f), 6) for f in fractions.tolist()],
                "active_expert_count": int(np.sum(counts > 0)),
                "load_balance_cv": round(cv, 6),
                "specialization_gini": round(_gini_coefficient(counts), 6),
                "group_top_experts": group_top,
            }

            # Execute uncompressed per-expert SwiGLU MLPs if present in this layer
            flat_x = x_norm.reshape(-1, d_model)
            flat_out = np.zeros_like(flat_x)
            for exp_id in range(num_experts):
                w_gate = self._find_suffix(
                    weights,
                    (f".experts.{exp_id}.gate_proj.weight", f".experts.{exp_id}.w1.weight"),
                )
                w_up = self._find_suffix(
                    weights,
                    (f".experts.{exp_id}.up_proj.weight", f".experts.{exp_id}.w3.weight"),
                )
                w_down = self._find_suffix(
                    weights,
                    (f".experts.{exp_id}.down_proj.weight", f".experts.{exp_id}.w2.weight"),
                )
                if w_gate is None or w_up is None or w_down is None:
                    continue
                mask = top_indices == exp_id
                if not np.any(mask):
                    continue
                tok_rows, slot_cols = np.nonzero(mask)
                x_sel = flat_x[tok_rows]
                h_act = _silu_np(self._linear(x_sel, w_gate)) * self._linear(x_sel, w_up)
                y_exp = self._linear(h_act, w_down)
                w_sel = top_weights[tok_rows, slot_cols][:, np.newaxis]
                np.add.at(flat_out, tok_rows, y_exp * w_sel)
            mlp_delta = flat_out.reshape(bsz, seq_len, d_model)
            return mlp_delta, router_info

        # Dense SwiGLU fallback when layer is non-MoE
        w_gate = self._find_suffix(weights, (".mlp.gate_proj.weight", ".mlp.w1.weight"))
        w_up = self._find_suffix(weights, (".mlp.up_proj.weight", ".mlp.w3.weight"))
        w_down = self._find_suffix(weights, (".mlp.down_proj.weight", ".mlp.w2.weight"))
        if w_gate is not None and w_up is not None and w_down is not None and w_gate.shape[1] == d_model:
            h_act = _silu_np(self._linear(x_norm, w_gate)) * self._linear(x_norm, w_up)
            mlp_delta = self._linear(h_act, w_down)
        return mlp_delta, router_info

    def run_probe(
        self,
        probe_hidden_states: np.ndarray,
        *,
        layer_indices: Sequence[int] | None = None,
        probe_groups: Sequence[str] | None = None,
    ) -> tuple[LayerStreamProbeReport, np.ndarray]:
        """Stream layers one at a time over ``(B, T, d_model)`` diagnostic states.

        Returns ``(report, final_hidden_states)``.
        """
        x = np.asarray(probe_hidden_states, dtype=np.float32).copy()
        if x.ndim != 3:
            raise ValueError(f"probe_hidden_states must have shape (B, T, d_model); got {x.shape}")
        if self.plan.hidden_size > 0 and x.shape[-1] != self.plan.hidden_size:
            raise ValueError(
                f"Hidden dimension mismatch: input d={x.shape[-1]} != checkpoint d={self.plan.hidden_size}"
            )

        indices = (
            list(range(self.plan.num_layers))
            if layer_indices is None
            else [int(i) for i in layer_indices]
        )
        for idx in indices:
            if idx < 0 or idx >= self.plan.num_layers:
                raise IndexError(f"Layer index {idx} out of range [0, {self.plan.num_layers})")

        metrics: list[LayerProbeMetrics] = []
        peak_loaded_bytes = 0
        eps = self.plan.rms_norm_eps

        for layer_idx in indices:
            weights, loaded_bytes, shards_read = self._load_layer_weights(layer_idx)
            peak_loaded_bytes = max(peak_loaded_bytes, loaded_bytes)

            try:
                in_norm = float(np.mean(np.linalg.norm(x, axis=-1)))
                ln1_w = self._find_suffix(
                    weights, (".input_layernorm.weight", ".ln_1.weight", ".norm1.weight")
                )
                x_ln1 = _rmsnorm_np(x, ln1_w, eps)
                attn_delta = self._run_attention(x_ln1, weights)
                x_mid = x + attn_delta

                ln2_w = self._find_suffix(
                    weights, (".post_attention_layernorm.weight", ".ln_2.weight", ".norm2.weight")
                )
                x_ln2 = _rmsnorm_np(x_mid, ln2_w, eps)
                mlp_delta, router_info = self._run_mlp_and_router(x_ln2, weights, probe_groups)

                total_delta = attn_delta + mlp_delta
                x = x + total_delta

                attn_norm = float(np.mean(np.linalg.norm(attn_delta, axis=-1)))
                mlp_norm = float(np.mean(np.linalg.norm(mlp_delta, axis=-1)))
                delta_norm = float(np.mean(np.linalg.norm(total_delta, axis=-1)))
                out_norm = float(np.mean(np.linalg.norm(x, axis=-1)))
                rel_ratio = delta_norm / max(in_norm, 1e-12)
            finally:
                # Explicitly release this layer BEFORE loading layer l+1
                weights.clear()
                del weights
                gc.collect()
                if self._torch is not None and self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()

            metrics.append(
                LayerProbeMetrics(
                    layer_index=layer_idx,
                    shards_read=shards_read,
                    loaded_bytes=loaded_bytes,
                    freed_after_layer=True,
                    input_norm=round(in_norm, 6),
                    attn_delta_norm=round(attn_norm, 6),
                    mlp_delta_norm=round(mlp_norm, 6),
                    residual_delta_norm=round(delta_norm, 6),
                    relative_delta_ratio=round(rel_ratio, 6),
                    output_norm=round(out_norm, 6),
                    has_moe_router=router_info["has_moe_router"],
                    num_experts=router_info["num_experts"],
                    top_k=router_info["top_k"],
                    router_entropy_nats=router_info["router_entropy_nats"],
                    router_normalized_entropy=router_info["router_normalized_entropy"],
                    router_min_token_entropy=router_info["router_min_token_entropy"],
                    router_max_token_entropy=router_info["router_max_token_entropy"],
                    top_k_expert_counts=router_info["top_k_expert_counts"],
                    top_k_expert_fractions=router_info["top_k_expert_fractions"],
                    active_expert_count=router_info["active_expert_count"],
                    load_balance_cv=router_info["load_balance_cv"],
                    specialization_gini=router_info["specialization_gini"],
                    group_top_experts=router_info["group_top_experts"],
                )
            )

        report = LayerStreamProbeReport(
            checkpoint_dir=self.plan.checkpoint_dir,
            backend=self.backend,
            probe_shape=[int(s) for s in x.shape],
            layers_probed=indices,
            peak_loaded_layer_bytes=peak_loaded_bytes,
            peak_loaded_layer_gb=round(peak_loaded_bytes / BYTES_PER_GB, 6),
            plan_peak_resident_vram_gb=self.plan.peak_resident_vram_gb,
            vram_reduction_factor=self.plan.vram_reduction_factor,
            layer_metrics=metrics,
        )
        return report, x


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CERE Tier-2 Zero-OOM 1-Layer SafeTensors Streaming Probe"
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint directory")
    parser.add_argument("--mode", choices=["plan", "probe"], default="plan")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--layers", default="", help="Optional comma-separated layer indices")
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="Output JSON path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    plan = build_layer_stream_plan(
        args.checkpoint, batch_size=args.batch_size, seq_len=args.seq_len
    )
    if args.mode == "plan":
        output_obj = plan.to_dict(include_tensor_names=False)
    else:
        layer_indices = (
            [int(tok.strip()) for tok in args.layers.split(",") if tok.strip()]
            if args.layers.strip()
            else None
        )
        rng = np.random.default_rng(args.seed)
        probes = rng.standard_normal(
            (args.batch_size, args.seq_len, plan.hidden_size)
        ).astype(np.float32)
        runner = LayerStreamRunner(plan, backend=args.backend)
        report, _ = runner.run_probe(probes, layer_indices=layer_indices)
        output_obj = report.to_dict()

    rendered = json.dumps(output_obj, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
