#!/usr/bin/env python3
"""Wave 15 (#1241-#1250): EMO Sub-Model Materializer & Document-Modular MoE Engine.

Zero-mmap ``os.pread`` SafeTensors physical expert slicer and domain packer
implementing Ai2 EMO (Emergent Modularity) selective sub-model materialization:

  1. ``materialize_emo_submodel``:
     Strictly ``os.pread``-only (zero ``mmap``!) SafeTensors slicer that extracts
     selected ``12.5%`` (``16/128``) or ``25%`` (``32/128``) experts per layer
     into a standalone compact SafeTensors checkpoint + updated ``config.json``
     (``num_experts=k``) + **re-indexed router weights** (``[0..E-1] -> [0..k-1]``).
  2. ``DomainExpertCalibrationProfiler`` / ``profile_domain_experts``:
     Calibrates per-layer expert affinities for ``systems_rust_code``,
     ``math_and_proofs``, ``security_hardening``, and ``concurrency_protocols``.
  3. ``pack_union_of_domains``:
     Union-of-domains expert packer (e.g., ``systems_rust_code ∪ math_and_proofs``)
     with Jaccard overlap tracking and budget-constrained marginal coverage packing.
  4. ``estimate_submodel_savings``:
     Exact disk, VRAM, KV-cache headroom, and memory-bandwidth savings estimator.
  5. ``DocumentModularMoELoss``:
     Clean PyTorch ``nn.Module`` (with graceful ``TORCH_AVAILABLE`` fallback and
     exact NumPy reference) implementing EMO document-level modular routing
     regularization (maximizing Document-Expert Mutual Information).
  6. ``verify_differential_output_equivalence``:
     Zero-mmap differential verifier proving ``< 1e-4`` max absolute output error
     between the physically materialized compact sub-model and the masked full
     checkpoint across every layer and test vector.
  7. ``generate_gpu0_deployment_spec``:
     Local GPU-0 (RTX 5090 32GB) deployment & router-registration spec generator.

All timestamps strictly use Eastern Time (``America/New_York``, ET).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - graceful fallback when torch absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_MATERIALIZATION_MANIFEST = "cere.emo_submodel.materialization_manifest/v1"
SCHEMA_DOMAIN_PROFILE = "cere.emo_submodel.domain_calibration/v1"
SCHEMA_UNION_PACK = "cere.emo_submodel.union_pack/v1"
SCHEMA_SAVINGS_ESTIMATE = "cere.emo_submodel.savings_estimate/v1"
SCHEMA_EQUIVALENCE_REPORT = "cere.emo_submodel.differential_equivalence/v1"
SCHEMA_GPU0_DEPLOYMENT = "cere.emo_submodel.gpu0_deployment_spec/v1"

MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024

CANONICAL_CALIBRATION_DOMAINS: tuple[str, ...] = (
    "systems_rust_code",
    "math_and_proofs",
    "security_hardening",
    "concurrency_protocols",
)

DTYPE_BYTE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

# Tensor naming patterns for MoE routers and experts
LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")
PER_EXPERT_RE = re.compile(
    r"^(?P<prefix>.*(?:layers|h|blocks)\.(?P<layer>\d+)\.(?:mlp|block_sparse_moe|moe|feed_forward|ffn)\.experts\.)"
    r"(?P<eid>\d+)\.(?P<suffix>.+)$"
)
PACKED_EXPERT_RE = re.compile(
    r"^(?P<prefix>.*(?:layers|h|blocks)\.(?P<layer>\d+)\.(?:mlp|block_sparse_moe|moe|feed_forward|ffn)\.experts\.)"
    r"(?P<name>gate_up_proj|down_proj|up_proj|gate_proj|w1|w2|w3|w13_weight|w2_weight)(?P<tail>\..+)?$"
)
ROUTER_TENSOR_RE = re.compile(
    r"^(?P<prefix>.*(?:layers|h|blocks)\.(?P<layer>\d+)\.(?:mlp|block_sparse_moe|moe|feed_forward|ffn)\.)"
    r"(?P<gate>(?:gate|router)(?:\.gate)?)\.(?P<leaf>weight|bias|e_score_correction_bias)$"
)


# ---------------------------------------------------------------------------
# Timezone (Strictly Eastern Time) & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def now_et() -> dt.datetime:
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def format_et(ts: dt.datetime | None = None) -> str:
    cur = ts.astimezone(ET_ZONE) if ts is not None else now_et()
    tz_abbr = cur.tzname() or "ET"
    return f"{cur.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def format_et_iso(ts: dt.datetime | None = None) -> str:
    return (ts or now_et()).astimezone(ET_ZONE).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    return _atomic_write_bytes(path, text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Zero-mmap os.pread SafeTensors Reader & Compact Writer
# ---------------------------------------------------------------------------


def pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read exactly ``size`` bytes at ``offset`` using ``os.pread`` (zero mmap)."""
    chunks: list[bytes] = []
    remaining = int(size)
    cursor = int(offset)
    while remaining > 0:
        chunk = os.pread(fd, remaining, cursor)
        if not chunk:
            raise EOFError(
                f"Unexpected EOF during os.pread at offset={cursor}, remaining={remaining}"
            )
        chunks.append(chunk)
        n = len(chunk)
        remaining -= n
        cursor += n
    return b"".join(chunks)


@dataclass(frozen=True)
class SafeTensorEntry:
    """Metadata entry for a single tensor in a SafeTensors shard."""

    name: str
    shard_path: Path
    dtype: str
    shape: tuple[int, ...]
    data_offset_start: int
    data_offset_end: int
    data_base_offset: int

    @property
    def nbytes(self) -> int:
        return self.data_offset_end - self.data_offset_start

    @property
    def file_offset_start(self) -> int:
        return self.data_base_offset + self.data_offset_start


class ZeroMmapSafeTensorsIndex:
    """Multi-shard SafeTensors index backed strictly by ``os.pread`` (never mmap)."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.shards: list[Path] = sorted(self.checkpoint_dir.glob("*.safetensors"))
        if not self.shards:
            raise FileNotFoundError(f"No .safetensors files found in {self.checkpoint_dir}")
        self.entries: dict[str, SafeTensorEntry] = {}
        self.shard_metadata: dict[str, dict[str, str]] = {}
        self._scan_headers()

    def _scan_headers(self) -> None:
        for shard in self.shards:
            fd = os.open(str(shard), os.O_RDONLY)
            try:
                header_len_raw = pread_exact(fd, 8, 0)
                (header_len,) = struct.unpack("<Q", header_len_raw)
                if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
                    raise ValueError(
                        f"Invalid SafeTensors header length {header_len} in {shard}"
                    )
                header_bytes = pread_exact(fd, header_len, 8)
                header_obj = json.loads(header_bytes.decode("utf-8"))
                data_base = 8 + header_len
                meta = header_obj.get("__metadata__")
                if isinstance(meta, dict):
                    self.shard_metadata[shard.name] = {str(k): str(v) for k, v in meta.items()}
                for tname, info in header_obj.items():
                    if tname == "__metadata__":
                        continue
                    offsets = info["data_offsets"]
                    self.entries[tname] = SafeTensorEntry(
                        name=tname,
                        shard_path=shard,
                        dtype=str(info["dtype"]).upper(),
                        shape=tuple(int(d) for d in info["shape"]),
                        data_offset_start=int(offsets[0]),
                        data_offset_end=int(offsets[1]),
                        data_base_offset=data_base,
                    )
            finally:
                os.close(fd)

    def read_raw_bytes(self, name: str) -> bytes:
        entry = self.entries[name]
        fd = os.open(str(entry.shard_path), os.O_RDONLY)
        try:
            return pread_exact(fd, entry.nbytes, entry.file_offset_start)
        finally:
            os.close(fd)

    def read_axis0_slices_raw(self, name: str, indices: Sequence[int]) -> bytes:
        """Read ONLY selected axis-0 slices of a tensor via ``os.pread`` (zero full-tensor load)."""
        entry = self.entries[name]
        if not entry.shape:
            raise ValueError(f"Cannot slice 0-D tensor {name}")
        dim0 = entry.shape[0]
        elem_size = DTYPE_BYTE_SIZES[entry.dtype]
        row_elems = 1
        for d in entry.shape[1:]:
            row_elems *= d
        row_bytes = row_elems * elem_size

        chunks: list[bytes] = []
        fd = os.open(str(entry.shard_path), os.O_RDONLY)
        try:
            for idx in indices:
                i = int(idx)
                if not (0 <= i < dim0):
                    raise IndexError(f"Index {i} out of bounds for tensor {name} axis-0 dim {dim0}")
                chunks.append(pread_exact(fd, row_bytes, entry.file_offset_start + i * row_bytes))
        finally:
            os.close(fd)
        return b"".join(chunks)

    def read_array(self, name: str) -> np.ndarray:
        entry = self.entries[name]
        raw = self.read_raw_bytes(name)
        return decode_safetensors_bytes(raw, entry.dtype, entry.shape)


def decode_safetensors_bytes(raw: bytes, dtype: str, shape: Sequence[int]) -> np.ndarray:
    """Decode raw SafeTensors bytes into a NumPy array (BF16/F16/F32/F64/I*/U*)."""
    dt_up = dtype.upper()
    if dt_up == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    elif dt_up == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dt_up == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
    elif dt_up == "F64":
        arr = np.frombuffer(raw, dtype="<f8").copy()
    elif dt_up == "I64":
        arr = np.frombuffer(raw, dtype="<i8").copy()
    elif dt_up == "I32":
        arr = np.frombuffer(raw, dtype="<i4").copy()
    elif dt_up == "I16":
        arr = np.frombuffer(raw, dtype="<i2").copy()
    elif dt_up == "I8":
        arr = np.frombuffer(raw, dtype="<i1").copy()
    elif dt_up == "U64":
        arr = np.frombuffer(raw, dtype="<u8").copy()
    elif dt_up == "U32":
        arr = np.frombuffer(raw, dtype="<u4").copy()
    elif dt_up == "U16":
        arr = np.frombuffer(raw, dtype="<u2").copy()
    elif dt_up == "U8":
        arr = np.frombuffer(raw, dtype="<u1").copy()
    elif dt_up == "BOOL":
        arr = np.frombuffer(raw, dtype=np.bool_).copy()
    else:
        raise ValueError(f"Unsupported SafeTensors dtype: {dtype!r}")
    return arr.reshape(tuple(int(d) for d in shape))


def write_safetensors_raw(
    path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a canonical SafeTensors file from ``{name: (dtype, shape, raw_bytes)}``."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype, shape, raw = tensors[name]
        nbytes = len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + nbytes],
        }
        blobs.append(raw)
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    # 8-byte alignment pad for clean direct reads
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    prefix = struct.pack("<Q", len(header_bytes))
    full_blob = b"".join([prefix, header_bytes, *blobs])
    return _atomic_write_bytes(path, full_blob)


def encode_numpy_to_safetensors_entry(
    arr: np.ndarray,
    dtype_override: str | None = None,
) -> tuple[str, tuple[int, ...], bytes]:
    """Encode a NumPy array into ``(safetensors_dtype, shape, raw_bytes)``."""
    shape = tuple(int(d) for d in arr.shape)
    if dtype_override is not None and dtype_override.upper() == "BF16":
        f32 = np.ascontiguousarray(arr, dtype="<f4")
        u32 = f32.view(np.uint32)
        u16 = (u32 >> 16).astype("<u2")
        return "BF16", shape, u16.tobytes()

    dtype_map = {
        np.dtype("float32"): ("F32", "<f4"),
        np.dtype("float16"): ("F16", "<f2"),
        np.dtype("float64"): ("F64", "<f8"),
        np.dtype("int64"): ("I64", "<i8"),
        np.dtype("int32"): ("I32", "<i4"),
        np.dtype("int16"): ("I16", "<i2"),
        np.dtype("int8"): ("I8", "<i1"),
        np.dtype("uint16"): ("U16", "<u2"),
        np.dtype("uint8"): ("U8", "<u1"),
    }
    if arr.dtype not in dtype_map:
        arr = arr.astype(np.float32)
    st_dtype, np_le = dtype_map[arr.dtype]
    return st_dtype, shape, np.ascontiguousarray(arr, dtype=np_le).tobytes()


def write_synthetic_moe_safetensors_checkpoint(
    out_dir: Path,
    num_layers: int = 2,
    d_model: int = 32,
    expert_hidden_dim: int = 48,
    num_experts: int = 16,
    top_k: int = 2,
    vocab_size: int = 128,
    packed_experts: bool = False,
    include_shared_expert: bool = True,
    dtype: str = "F32",
    seed: int = 7,
) -> Path:
    """Create a realistic synthetic MoE SafeTensors checkpoint + ``config.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def _add(name: str, arr: np.ndarray) -> None:
        if dtype.upper() == "BF16":
            tensors[name] = encode_numpy_to_safetensors_entry(arr.astype(np.float32), dtype_override="BF16")
        elif dtype.upper() == "F16":
            tensors[name] = encode_numpy_to_safetensors_entry(arr.astype(np.float16))
        else:
            tensors[name] = encode_numpy_to_safetensors_entry(arr.astype(np.float32))

    _add("model.embed_tokens.weight", rng.standard_normal((vocab_size, d_model)) * 0.05)
    _add("model.norm.weight", np.ones((d_model,), dtype=np.float32))

    for l in range(num_layers):
        p = f"model.layers.{l}"
        _add(f"{p}.input_layernorm.weight", np.ones((d_model,), dtype=np.float32))
        _add(f"{p}.post_attention_layernorm.weight", np.ones((d_model,), dtype=np.float32))
        _add(f"{p}.self_attn.q_proj.weight", rng.standard_normal((d_model, d_model)) * 0.04)
        _add(f"{p}.self_attn.o_proj.weight", rng.standard_normal((d_model, d_model)) * 0.04)
        # Router gate weights + aux-free bias
        _add(f"{p}.mlp.gate.weight", rng.standard_normal((num_experts, d_model)) * 0.15)
        _add(f"{p}.mlp.gate.e_score_correction_bias", rng.standard_normal((num_experts,)) * 0.02)

        if packed_experts:
            _add(
                f"{p}.mlp.experts.gate_up_proj",
                rng.standard_normal((num_experts, 2 * expert_hidden_dim, d_model)) * 0.06,
            )
            _add(
                f"{p}.mlp.experts.down_proj",
                rng.standard_normal((num_experts, d_model, expert_hidden_dim)) * 0.06,
            )
        else:
            for e in range(num_experts):
                _add(
                    f"{p}.mlp.experts.{e}.gate_proj.weight",
                    rng.standard_normal((expert_hidden_dim, d_model)) * 0.06,
                )
                _add(
                    f"{p}.mlp.experts.{e}.up_proj.weight",
                    rng.standard_normal((expert_hidden_dim, d_model)) * 0.06,
                )
                _add(
                    f"{p}.mlp.experts.{e}.down_proj.weight",
                    rng.standard_normal((d_model, expert_hidden_dim)) * 0.06,
                )

        if include_shared_expert:
            _add(f"{p}.mlp.shared_expert.gate_proj.weight", rng.standard_normal((expert_hidden_dim, d_model)) * 0.05)
            _add(f"{p}.mlp.shared_expert.up_proj.weight", rng.standard_normal((expert_hidden_dim, d_model)) * 0.05)
            _add(f"{p}.mlp.shared_expert.down_proj.weight", rng.standard_normal((d_model, expert_hidden_dim)) * 0.05)

    write_safetensors_raw(
        out_dir / "model.safetensors",
        tensors,
        metadata={"format": "pt", "generated_at_et": format_et()},
    )
    config = {
        "architectures": ["EmoMoEForCausalLM"],
        "model_type": "emo_moe",
        "hidden_size": d_model,
        "num_hidden_layers": num_layers,
        "intermediate_size": expert_hidden_dim,
        "moe_intermediate_size": expert_hidden_dim,
        "num_experts": num_experts,
        "num_local_experts": num_experts,
        "n_routed_experts": num_experts,
        "num_experts_per_tok": top_k,
        "vocab_size": vocab_size,
        "generated_at_et": format_et(),
    }
    _atomic_write_json(out_dir / "config.json", config)
    return out_dir


# ---------------------------------------------------------------------------
# 1. Zero-mmap Physical EMO Sub-Model Materializer
# ---------------------------------------------------------------------------


def _infer_num_experts_per_layer(index: ZeroMmapSafeTensorsIndex) -> dict[int, int]:
    per_layer: dict[int, int] = {}
    for name, entry in index.entries.items():
        m_router = ROUTER_TENSOR_RE.match(name)
        if m_router and m_router.group("leaf") == "weight":
            layer = int(m_router.group("layer"))
            per_layer[layer] = max(per_layer.get(layer, 0), entry.shape[0])
            continue
        m_packed = PACKED_EXPERT_RE.match(name)
        if m_packed:
            layer = int(m_packed.group("layer"))
            per_layer[layer] = max(per_layer.get(layer, 0), entry.shape[0])
            continue
        m_per = PER_EXPERT_RE.match(name)
        if m_per:
            layer = int(m_per.group("layer"))
            eid = int(m_per.group("eid"))
            per_layer[layer] = max(per_layer.get(layer, 0), eid + 1)
    return per_layer


def materialize_emo_submodel(
    source_checkpoint_dir: Path | str,
    output_dir: Path | str,
    selected_experts_by_layer: Mapping[int, Sequence[int]] | Sequence[int],
    domain_label: str = "custom",
) -> dict[str, Any]:
    """Physically slice selected experts from a SafeTensors MoE checkpoint via ``os.pread`` ONLY.

    Zero ``mmap`` calls! Reads only selected expert slices and dense/attention
    weights, re-indexes router weights and per-expert tensors from ``[0..E-1]``
    to ``[0..k-1]``, writes a standalone ``model.safetensors`` + updated
    ``config.json`` + ``materialization_manifest.json``.
    """
    src_dir = Path(source_checkpoint_dir)
    dst_dir = Path(output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    index = ZeroMmapSafeTensorsIndex(src_dir)
    layer_expert_counts = _infer_num_experts_per_layer(index)
    if not layer_expert_counts:
        raise ValueError(f"No MoE router or expert tensors detected in {src_dir}")

    # Normalize selected_experts_by_layer to {layer_idx: sorted unique list[int]}
    normalized_selection: dict[int, list[int]] = {}
    for layer_idx, total_e in sorted(layer_expert_counts.items()):
        if isinstance(selected_experts_by_layer, Mapping):
            raw_sel = selected_experts_by_layer.get(
                layer_idx, selected_experts_by_layer.get(str(layer_idx))  # type: ignore[arg-type]
            )
            if raw_sel is None:
                raise KeyError(f"Missing selected expert list for layer {layer_idx}")
        else:
            raw_sel = selected_experts_by_layer
        # Deduplicate while preserving deterministic ascending order for clean re-indexing
        sel = sorted({int(e) for e in raw_sel})
        if not sel:
            raise ValueError(f"Selected expert list for layer {layer_idx} cannot be empty")
        if sel[0] < 0 or sel[-1] >= total_e:
            raise IndexError(
                f"Selected expert IDs {sel} out of bounds for layer {layer_idx} (num_experts={total_e})"
            )
        normalized_selection[layer_idx] = sel

    # Build old_eid -> new_eid [0..k-1] lookup per layer
    expert_id_map: dict[int, dict[int, int]] = {
        layer_idx: {old_eid: new_eid for new_eid, old_eid in enumerate(sel)}
        for layer_idx, sel in normalized_selection.items()
    }

    output_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    source_total_bytes = sum(e.nbytes for e in index.entries.values())
    bytes_read_via_pread = 0
    sliced_router_count = 0
    kept_expert_tensor_count = 0
    dropped_expert_tensor_count = 0

    for name, entry in sorted(index.entries.items()):
        # Case 1: Router weights / bias / e_score_correction_bias -> slice axis-0 & re-index!
        m_router = ROUTER_TENSOR_RE.match(name)
        if m_router:
            layer_idx = int(m_router.group("layer"))
            sel = normalized_selection[layer_idx]
            sliced_raw = index.read_axis0_slices_raw(name, sel)
            new_shape = (len(sel),) + entry.shape[1:]
            output_tensors[name] = (entry.dtype, new_shape, sliced_raw)
            bytes_read_via_pread += len(sliced_raw)
            sliced_router_count += 1
            continue

        # Case 2: Per-expert tensor (`...experts.<old_eid>.<suffix>`) -> keep & rename to new_eid
        m_per = PER_EXPERT_RE.match(name)
        if m_per:
            layer_idx = int(m_per.group("layer"))
            old_eid = int(m_per.group("eid"))
            layer_map = expert_id_map[layer_idx]
            if old_eid not in layer_map:
                dropped_expert_tensor_count += 1
                continue
            new_eid = layer_map[old_eid]
            new_name = f"{m_per.group('prefix')}{new_eid}.{m_per.group('suffix')}"
            raw = index.read_raw_bytes(name)
            output_tensors[new_name] = (entry.dtype, entry.shape, raw)
            bytes_read_via_pread += len(raw)
            kept_expert_tensor_count += 1
            continue

        # Case 3: Packed 3D expert tensor (`...experts.{gate_up_proj,down_proj,...}`) -> slice axis-0!
        m_packed = PACKED_EXPERT_RE.match(name)
        if m_packed:
            layer_idx = int(m_packed.group("layer"))
            sel = normalized_selection[layer_idx]
            sliced_raw = index.read_axis0_slices_raw(name, sel)
            new_shape = (len(sel),) + entry.shape[1:]
            output_tensors[name] = (entry.dtype, new_shape, sliced_raw)
            bytes_read_via_pread += len(sliced_raw)
            kept_expert_tensor_count += 1
            continue

        # Case 4: Shared / dense / attention / norm / embedding tensor -> copy verbatim via os.pread
        raw = index.read_raw_bytes(name)
        output_tensors[name] = (entry.dtype, entry.shape, raw)
        bytes_read_via_pread += len(raw)

    # Determine new k (uniform if all layers share k, else max)
    kept_counts = sorted({len(sel) for sel in normalized_selection.values()})
    orig_counts = sorted(set(layer_expert_counts.values()))
    new_num_experts = kept_counts[0] if len(kept_counts) == 1 else max(kept_counts)
    orig_num_experts = orig_counts[0] if len(orig_counts) == 1 else max(orig_counts)
    retention_fraction = float(new_num_experts) / max(float(orig_num_experts), 1.0)

    out_st_path = dst_dir / "model.safetensors"
    st_metadata = {
        "format": "pt",
        "emo_materialized": "true",
        "emo_domain": domain_label,
        "emo_source_num_experts": str(orig_num_experts),
        "emo_kept_num_experts": str(new_num_experts),
        "emo_retention_fraction": f"{retention_fraction:.6f}",
        "emo_expert_id_map": json.dumps(
            {str(l): {str(k): v for k, v in m.items()} for l, m in expert_id_map.items()},
            separators=(",", ":"),
            sort_keys=True,
        ),
        "generated_at_et": format_et(),
    }
    write_safetensors_raw(out_st_path, output_tensors, metadata=st_metadata)

    # Update config.json
    src_cfg_path = src_dir / "config.json"
    cfg: dict[str, Any] = {}
    if src_cfg_path.is_file():
        cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    cfg["num_experts"] = new_num_experts
    if "num_local_experts" in cfg or True:
        cfg["num_local_experts"] = new_num_experts
    if "n_routed_experts" in cfg:
        cfg["n_routed_experts"] = new_num_experts
    if "num_experts_per_tok" in cfg:
        cfg["num_experts_per_tok"] = min(int(cfg["num_experts_per_tok"]), new_num_experts)
    cfg["emo_materialized"] = True
    cfg["emo_domain"] = domain_label
    cfg["emo_source_num_experts"] = orig_num_experts
    cfg["emo_retention_fraction"] = round(retention_fraction, 6)
    cfg["emo_selected_experts_by_layer"] = {str(l): sel for l, sel in normalized_selection.items()}
    cfg["generated_at_et"] = format_et()
    out_cfg_path = _atomic_write_json(dst_dir / "config.json", cfg)

    materialized_total_bytes = sum(len(v[2]) for v in output_tensors.values())
    manifest: dict[str, Any] = {
        "schema": SCHEMA_MATERIALIZATION_MANIFEST,
        "generated_at_et": format_et(),
        "generated_at_et_iso": format_et_iso(),
        "source_checkpoint_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "output_safetensors": str(out_st_path),
        "output_safetensors_sha256": sha256_file(out_st_path),
        "output_config": str(out_cfg_path),
        "domain_label": domain_label,
        "zero_mmap_io_mode": "os.pread",
        "source_num_experts": orig_num_experts,
        "materialized_num_experts": new_num_experts,
        "retention_fraction": round(retention_fraction, 6),
        "num_layers_sliced": len(normalized_selection),
        "sliced_router_tensors": sliced_router_count,
        "kept_expert_tensors": kept_expert_tensor_count,
        "dropped_expert_tensors": dropped_expert_tensor_count,
        "source_tensor_bytes": int(source_total_bytes),
        "materialized_tensor_bytes": int(materialized_total_bytes),
        "bytes_read_via_pread": int(bytes_read_via_pread),
        "disk_reduction_pct": round(
            100.0 * (1.0 - materialized_total_bytes / max(source_total_bytes, 1)), 4
        ),
        "selected_experts_by_layer": {str(l): sel for l, sel in normalized_selection.items()},
        "expert_id_map": {
            str(l): {str(old_id): new_id for old_id, new_id in m.items()}
            for l, m in expert_id_map.items()
        },
    }
    _atomic_write_json(dst_dir / "materialization_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 2. Domain Expert Calibration Profiler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainCalibrationProfile:
    """Per-domain expert affinity & selection profile across layers."""

    domain: str
    num_experts: int
    retention_fraction: float
    target_k: int
    selected_experts_by_layer: dict[int, list[int]]
    per_layer_affinity_scores: dict[int, list[float]]
    per_layer_domain_mass_captured: dict[int, float]
    mean_domain_mass_captured: float
    mean_specialization_lift: float
    calibrated_at_et: str = field(default_factory=format_et)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_DOMAIN_PROFILE,
            "domain": self.domain,
            "num_experts": self.num_experts,
            "retention_fraction": self.retention_fraction,
            "target_k": self.target_k,
            "selected_experts_by_layer": {str(k): v for k, v in self.selected_experts_by_layer.items()},
            "per_layer_affinity_scores": {
                str(k): [round(float(x), 6) for x in v]
                for k, v in self.per_layer_affinity_scores.items()
            },
            "per_layer_domain_mass_captured": {
                str(k): round(float(v), 6) for k, v in self.per_layer_domain_mass_captured.items()
            },
            "mean_domain_mass_captured": round(self.mean_domain_mass_captured, 6),
            "mean_specialization_lift": round(self.mean_specialization_lift, 6),
            "calibrated_at_et": self.calibrated_at_et,
        }


def profile_domain_experts(
    domain_routing_counts: Mapping[str, Mapping[int, Sequence[float]]],
    retention_fraction: float = 0.125,
    target_k: int | None = None,
    lift_weight: float = 0.35,
) -> dict[str, DomainCalibrationProfile]:
    """Calibrate per-layer expert rankings for each domain (e.g. Rust, Math, Security, Concurrency).

    Args:
        domain_routing_counts: ``{domain_name: {layer_idx: [count_or_prob_for_e0, ...]}}``
        retention_fraction: Fraction of experts to keep (``0.125`` = ``16/128``, ``0.25`` = ``32/128``).
        target_k: Optional explicit integer ``k`` overriding ``retention_fraction``.
        lift_weight: Weight blending raw domain routing mass with TF-IDF specificity lift.
    """
    if not domain_routing_counts:
        raise ValueError("domain_routing_counts cannot be empty")

    # Compute background distribution per layer across all calibration domains
    all_layers = sorted(
        {int(l) for layer_map in domain_routing_counts.values() for l in layer_map.keys()}
    )
    bg_dist: dict[int, np.ndarray] = {}
    num_experts_ref: int | None = None

    for layer in all_layers:
        accum = None
        for d_map in domain_routing_counts.values():
            if layer not in d_map:
                continue
            vec = np.asarray(d_map[layer], dtype=np.float64)
            vec = np.maximum(vec, 0.0)
            s = float(np.sum(vec))
            p = vec / s if s > 0 else np.full_like(vec, 1.0 / len(vec))
            accum = p.copy() if accum is None else accum + p
            num_experts_ref = len(vec) if num_experts_ref is None else num_experts_ref
        assert accum is not None
        bg_dist[layer] = accum / max(float(np.sum(accum)), 1e-12)

    assert num_experts_ref is not None
    k = int(target_k) if target_k is not None else max(1, int(round(num_experts_ref * retention_fraction)))
    k = min(k, num_experts_ref)
    eff_frac = float(k) / float(num_experts_ref)

    profiles: dict[str, DomainCalibrationProfile] = {}
    for domain, layer_map in domain_routing_counts.items():
        sel_by_layer: dict[int, list[int]] = {}
        aff_by_layer: dict[int, list[float]] = {}
        mass_by_layer: dict[int, float] = {}
        lifts: list[float] = []

        for layer in sorted(layer_map.keys()):
            vec = np.maximum(np.asarray(layer_map[layer], dtype=np.float64), 0.0)
            total = float(np.sum(vec))
            p_dom = vec / total if total > 0 else np.full_like(vec, 1.0 / len(vec))
            p_bg = bg_dist[layer]
            # Specificity lift = p_dom / (p_bg + eps), normalized
            lift = p_dom / (p_bg + 1e-9)
            lift_norm = lift / max(float(np.sum(lift)), 1e-12)
            affinity = (1.0 - lift_weight) * p_dom + lift_weight * lift_norm

            # Select top-k experts deterministically (ties broken by expert ID)
            order = sorted(range(len(affinity)), key=lambda i: (-float(affinity[i]), i))
            selected = sorted(order[:k])
            mass_captured = float(np.sum(p_dom[selected]))
            mean_lift = float(np.mean(lift[selected]))

            sel_by_layer[int(layer)] = selected
            aff_by_layer[int(layer)] = [float(x) for x in affinity.tolist()]
            mass_by_layer[int(layer)] = mass_captured
            lifts.append(mean_lift)

        profiles[domain] = DomainCalibrationProfile(
            domain=domain,
            num_experts=num_experts_ref,
            retention_fraction=round(eff_frac, 6),
            target_k=k,
            selected_experts_by_layer=sel_by_layer,
            per_layer_affinity_scores=aff_by_layer,
            per_layer_domain_mass_captured=mass_by_layer,
            mean_domain_mass_captured=float(np.mean(list(mass_by_layer.values()))) if mass_by_layer else 0.0,
            mean_specialization_lift=float(np.mean(lifts)) if lifts else 1.0,
        )
    return profiles


# ---------------------------------------------------------------------------
# 3. Union-of-Domains Expert Packer (e.g., Rust ∪ Math)
# ---------------------------------------------------------------------------


def pack_union_of_domains(
    profiles: Mapping[str, DomainCalibrationProfile],
    domains: Sequence[str] = ("systems_rust_code", "math_and_proofs"),
    max_experts_per_layer: int | None = None,
    domain_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Pack the union of experts across multiple calibrated domains (e.g., ``Rust ∪ Math``).

    When ``max_experts_per_layer`` is specified and the raw union exceeds it,
    ranks union experts by weighted max/sum domain affinity while guaranteeing
    balanced coverage across all requested domains.
    """
    missing = [d for d in domains if d not in profiles]
    if missing:
        raise KeyError(f"Missing calibrated profiles for domains: {missing}")
    if not domains:
        raise ValueError("domains cannot be empty")

    weights = {d: float((domain_weights or {}).get(d, 1.0)) for d in domains}
    num_experts = profiles[domains[0]].num_experts
    layers = sorted(profiles[domains[0]].selected_experts_by_layer.keys())

    packed_by_layer: dict[int, list[int]] = {}
    per_layer_stats: dict[str, Any] = {}
    jaccards: list[float] = []

    for layer in layers:
        sets = [set(profiles[d].selected_experts_by_layer[layer]) for d in domains]
        union_ids = sorted(set().union(*sets))
        inter_ids = sorted(set.intersection(*sets)) if len(sets) >= 2 else list(union_ids)
        jaccard = len(inter_ids) / max(len(union_ids), 1)
        jaccards.append(jaccard)

        if max_experts_per_layer is not None and len(union_ids) > max_experts_per_layer:
            # Score every candidate in the union by weighted affinity across requested domains
            scored: list[tuple[float, int]] = []
            for eid in union_ids:
                score = sum(
                    weights[d] * profiles[d].per_layer_affinity_scores[layer][eid]
                    for d in domains
                )
                scored.append((score, eid))
            scored.sort(key=lambda t: (-t[0], t[1]))
            chosen = sorted(eid for _, eid in scored[:max_experts_per_layer])
        else:
            chosen = union_ids

        packed_by_layer[layer] = chosen
        per_layer_stats[str(layer)] = {
            "raw_union_size": len(union_ids),
            "packed_size": len(chosen),
            "intersection_size": len(inter_ids),
            "jaccard_overlap": round(jaccard, 6),
            "retention_fraction": round(len(chosen) / max(num_experts, 1), 6),
        }

    avg_packed = float(np.mean([len(v) for v in packed_by_layer.values()])) if packed_by_layer else 0.0
    return {
        "schema": SCHEMA_UNION_PACK,
        "generated_at_et": format_et(),
        "domains": list(domains),
        "pack_label": " ∪ ".join(domains),
        "source_num_experts": num_experts,
        "mean_packed_experts_per_layer": round(avg_packed, 4),
        "mean_retention_fraction": round(avg_packed / max(num_experts, 1), 6),
        "mean_jaccard_overlap": round(float(np.mean(jaccards)) if jaccards else 0.0, 6),
        "selected_experts_by_layer": packed_by_layer,
        "per_layer_stats": per_layer_stats,
    }


# ---------------------------------------------------------------------------
# 4. Exact VRAM / Disk / Bandwidth Savings Estimator
# ---------------------------------------------------------------------------


def estimate_submodel_savings(
    num_layers: int = 24,
    d_model: int = 2048,
    expert_hidden_dim: int = 1024,
    total_experts: int = 128,
    kept_experts: int = 16,
    vocab_size: int = 100352,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    shared_expert_hidden_dim: int = 0,
    dtype_bytes: int = 2,
    gpu_vram_gb: float = 32.0,
    gpu_bandwidth_gbps: float = 1792.0,
    active_experts_per_tok: int = 8,
    batch_size_decode: int = 16,
) -> dict[str, Any]:
    """Compute exact disk, VRAM, KV-cache headroom, and memory-bandwidth savings."""
    if kept_experts <= 0 or kept_experts > total_experts:
        raise ValueError(f"kept_experts ({kept_experts}) must be in [1, {total_experts}]")

    head_dim = d_model // num_heads
    kv_dim = num_kv_heads * head_dim

    # Non-expert backbone parameters (embeddings + lm_head + attention + norms + shared experts)
    embed_and_head_params = 2 * vocab_size * d_model
    per_layer_attn_params = 2 * d_model * d_model + 2 * d_model * kv_dim + 2 * d_model
    per_layer_shared_params = 3 * d_model * shared_expert_hidden_dim if shared_expert_hidden_dim > 0 else 0
    non_expert_params = embed_and_head_params + num_layers * (per_layer_attn_params + per_layer_shared_params)

    # Routed experts + router weights
    per_expert_params = 3 * d_model * expert_hidden_dim
    full_routed_params = num_layers * (total_experts * per_expert_params + total_experts * d_model)
    kept_routed_params = num_layers * (kept_experts * per_expert_params + kept_experts * d_model)

    full_total_params = non_expert_params + full_routed_params
    sub_total_params = non_expert_params + kept_routed_params

    gb = 1024.0 ** 3
    full_bytes = full_total_params * dtype_bytes
    sub_bytes = sub_total_params * dtype_bytes
    saved_bytes = full_bytes - sub_bytes

    full_gb = full_bytes / gb
    sub_gb = sub_bytes / gb
    saved_gb = saved_bytes / gb
    reduction_pct = 100.0 * (saved_bytes / max(full_bytes, 1))

    # Effective active unique experts read during batched decode (coupon-collector expectation):
    # E[unique] = E * (1 - ((E - k_tok)/E)^B)
    def _expected_unique_experts(e_total: int, k_tok: int, bsz: int) -> float:
        k_eff = min(k_tok, e_total)
        p_miss = max(0.0, 1.0 - k_eff / float(e_total)) ** bsz
        return float(e_total) * (1.0 - p_miss)

    full_unique_exp = _expected_unique_experts(total_experts, active_experts_per_tok, batch_size_decode)
    sub_unique_exp = _expected_unique_experts(kept_experts, active_experts_per_tok, batch_size_decode)

    full_step_read_bytes = (
        (non_expert_params + num_layers * (full_unique_exp * per_expert_params + total_experts * d_model))
        * dtype_bytes
    )
    sub_step_read_bytes = (
        (non_expert_params + num_layers * (sub_unique_exp * per_expert_params + kept_experts * d_model))
        * dtype_bytes
    )
    bandwidth_reduction_pct = 100.0 * (1.0 - sub_step_read_bytes / max(full_step_read_bytes, 1.0))
    # Memory-bandwidth-bound decode step latency (ms)
    bw_bytes_per_sec = gpu_bandwidth_gbps * 1e9
    full_step_ms = (full_step_read_bytes / bw_bytes_per_sec) * 1000.0
    sub_step_ms = (sub_step_read_bytes / bw_bytes_per_sec) * 1000.0
    est_decode_speedup_x = full_step_ms / max(sub_step_ms, 1e-9)

    kv_headroom_full_gb = max(0.0, gpu_vram_gb - full_gb - 1.5)
    kv_headroom_sub_gb = max(0.0, gpu_vram_gb - sub_gb - 1.5)

    return {
        "schema": SCHEMA_SAVINGS_ESTIMATE,
        "generated_at_et": format_et(),
        "total_experts": int(total_experts),
        "kept_experts": int(kept_experts),
        "retention_fraction": round(kept_experts / float(total_experts), 6),
        "dtype_bytes": int(dtype_bytes),
        "full_model_params": int(full_total_params),
        "submodel_params": int(sub_total_params),
        "full_disk_gb": round(full_gb, 4),
        "submodel_disk_gb": round(sub_gb, 4),
        "disk_saved_gb": round(saved_gb, 4),
        "disk_reduction_pct": round(reduction_pct, 4),
        "full_vram_gb": round(full_gb, 4),
        "submodel_vram_gb": round(sub_gb, 4),
        "vram_saved_gb": round(saved_gb, 4),
        "vram_reduction_pct": round(reduction_pct, 4),
        "gpu_vram_gb": float(gpu_vram_gb),
        "fits_gpu0_full": bool(full_gb + 1.5 <= gpu_vram_gb),
        "fits_gpu0_submodel": bool(sub_gb + 1.5 <= gpu_vram_gb),
        "kv_cache_headroom_full_gb": round(kv_headroom_full_gb, 4),
        "kv_cache_headroom_submodel_gb": round(kv_headroom_sub_gb, 4),
        "kv_cache_headroom_gained_gb": round(kv_headroom_sub_gb - kv_headroom_full_gb, 4),
        "batch_decode_bandwidth_reduction_pct": round(bandwidth_reduction_pct, 4),
        "est_batched_decode_speedup_x": round(est_decode_speedup_x, 4),
    }


# ---------------------------------------------------------------------------
# 5. PyTorch DocumentModularMoELoss Auxiliary Regularizer (with NumPy fallback)
# ---------------------------------------------------------------------------


def document_modular_moe_loss_numpy(
    router_probs: np.ndarray,
    alpha_intra: float = 1.0,
    alpha_balance: float = 1.0,
    alpha_consistency: float = 0.5,
    eps: float = 1e-8,
) -> tuple[float, dict[str, float]]:
    """NumPy reference for ``DocumentModularMoELoss`` over ``router_probs`` ``(B, T, E)``."""
    probs = np.clip(np.asarray(router_probs, dtype=np.float64), eps, 1.0)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    if probs.ndim != 3:
        raise ValueError(f"Expected 3D router_probs (B, T, E), got shape {probs.shape}")
    _, _, num_experts = probs.shape
    max_h = math.log(max(num_experts, 2))

    # Per-document expert distribution p_doc: (B, E)
    p_doc = np.mean(probs, axis=1)
    h_doc = -np.sum(p_doc * np.log(np.clip(p_doc, eps, 1.0)), axis=-1)
    h_intra = float(np.mean(h_doc))

    # Batch-level marginal expert distribution p_batch: (E,)
    p_batch = np.mean(p_doc, axis=0)
    h_batch = float(-np.sum(p_batch * np.log(np.clip(p_batch, eps, 1.0))))

    # Intra-document token-to-document KL divergence: mean_{b,t} KL(p_{b,t} || p_doc[b])
    kl_tok = np.sum(
        probs * (np.log(np.clip(probs, eps, 1.0)) - np.log(np.clip(p_doc[:, None, :], eps, 1.0))),
        axis=-1,
    )
    mean_kl = float(np.mean(kl_tok))

    # Mutual Information I(Doc; Expert) = H(p_batch) - H_intra >= 0
    mutual_info = max(0.0, h_batch - h_intra)
    balance_penalty = max(0.0, max_h - h_batch)
    total_loss = alpha_intra * h_intra + alpha_balance * balance_penalty + alpha_consistency * mean_kl
    return float(total_loss), {
        "total_loss": round(float(total_loss), 6),
        "intra_doc_entropy": round(h_intra, 6),
        "batch_marginal_entropy": round(h_batch, 6),
        "mutual_information_nats": round(mutual_info, 6),
        "normalized_modularity_score": round(mutual_info / max_h, 6),
        "token_consistency_kl": round(mean_kl, 6),
    }


if TORCH_AVAILABLE:

    class DocumentModularMoELoss(nn.Module):
        """Ai2 EMO Document-Modular MoE Auxiliary Regularizer.

        Given per-token routing probabilities (or logits) of shape ``(B, T, E)``
        where each batch row is a coherent document, encourages:
          1. **Intra-document concentration**: low entropy ``H(p_doc)`` so each
             document routes predominantly to a compact specialist expert subset.
          2. **Inter-document load balance**: high batch marginal entropy
             ``H(p_batch)`` so distinct documents specialize onto *disjoint*
             expert modules (maximizing Document-Expert Mutual Information
             ``I(Doc; Expert) = H(p_batch) - E[H(p_doc)]``).
          3. **Intra-document token consistency**: low ``KL(p_{b,t} || p_doc[b])``
             so tokens within a document co-activate the same expert cluster.
        """

        def __init__(
            self,
            alpha_intra: float = 1.0,
            alpha_balance: float = 1.0,
            alpha_consistency: float = 0.5,
            from_logits: bool = False,
            eps: float = 1e-8,
        ) -> None:
            super().__init__()
            self.alpha_intra = float(alpha_intra)
            self.alpha_balance = float(alpha_balance)
            self.alpha_consistency = float(alpha_consistency)
            self.from_logits = bool(from_logits)
            self.eps = float(eps)

        def forward(
            self,
            router_outputs: torch.Tensor,
            return_metrics: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
            if router_outputs.ndim != 3:
                raise ValueError(
                    f"Expected 3D tensor (B, T, E), got shape {tuple(router_outputs.shape)}"
                )
            probs = F.softmax(router_outputs.float(), dim=-1) if self.from_logits else router_outputs.float()
            probs = torch.clamp(probs, min=self.eps)
            probs = probs / probs.sum(dim=-1, keepdim=True)

            num_experts = probs.size(-1)
            max_h = math.log(max(num_experts, 2))

            # (B, E)
            p_doc = probs.mean(dim=1)
            h_doc = -(p_doc * torch.log(torch.clamp(p_doc, min=self.eps))).sum(dim=-1)
            h_intra = h_doc.mean()

            # (E,)
            p_batch = p_doc.mean(dim=0)
            h_batch = -(p_batch * torch.log(torch.clamp(p_batch, min=self.eps))).sum()

            # Intra-document token-to-document KL
            kl_tok = (
                probs
                * (
                    torch.log(torch.clamp(probs, min=self.eps))
                    - torch.log(torch.clamp(p_doc.unsqueeze(1), min=self.eps))
                )
            ).sum(dim=-1)
            mean_kl = kl_tok.mean()

            balance_penalty = torch.clamp(torch.tensor(max_h, device=probs.device) - h_batch, min=0.0)
            loss = (
                self.alpha_intra * h_intra
                + self.alpha_balance * balance_penalty
                + self.alpha_consistency * mean_kl
            )
            if not return_metrics:
                return loss

            mi = float(torch.clamp(h_batch - h_intra, min=0.0).detach().cpu().item())
            metrics = {
                "total_loss": round(float(loss.detach().cpu().item()), 6),
                "intra_doc_entropy": round(float(h_intra.detach().cpu().item()), 6),
                "batch_marginal_entropy": round(float(h_batch.detach().cpu().item()), 6),
                "mutual_information_nats": round(mi, 6),
                "normalized_modularity_score": round(mi / max_h, 6),
                "token_consistency_kl": round(float(mean_kl.detach().cpu().item()), 6),
            }
            return loss, metrics

else:  # pragma: no cover

    class DocumentModularMoELoss:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch is required for DocumentModularMoELoss (use document_modular_moe_loss_numpy)")


# ---------------------------------------------------------------------------
# 6. Differential Output Equivalence Verifier (< 1e-4 max abs error)
# ---------------------------------------------------------------------------


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _run_moe_layer_forward_pread(
    index: ZeroMmapSafeTensorsIndex,
    layer_idx: int,
    hidden_states: np.ndarray,
    top_k: int = 2,
    allowed_experts: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute an exact MoE layer forward pass reading weights via zero-mmap ``os.pread``."""
    # Locate router weight & optional bias/correction_bias for this layer
    router_w_name: str | None = None
    router_b_name: str | None = None
    router_corr_name: str | None = None
    prefix_mlp: str | None = None

    for name in index.entries:
        m = ROUTER_TENSOR_RE.match(name)
        if not m or int(m.group("layer")) != layer_idx:
            continue
        prefix_mlp = m.group("prefix")
        leaf = m.group("leaf")
        if leaf == "weight":
            router_w_name = name
        elif leaf == "bias":
            router_b_name = name
        elif leaf == "e_score_correction_bias":
            router_corr_name = name

    if router_w_name is None or prefix_mlp is None:
        raise ValueError(f"Could not locate router weight for layer {layer_idx}")

    x = np.asarray(hidden_states, dtype=np.float64)
    w_router = index.read_array(router_w_name).astype(np.float64)  # (E, D)
    logits = x @ w_router.T  # (N, E)
    if router_b_name is not None:
        logits = logits + index.read_array(router_b_name).astype(np.float64)[None, :]
    if router_corr_name is not None:
        logits = logits + index.read_array(router_corr_name).astype(np.float64)[None, :]

    num_experts = w_router.shape[0]
    if allowed_experts is not None:
        mask = np.ones((num_experts,), dtype=bool)
        mask[list(allowed_experts)] = False
        logits = np.where(mask[None, :], -1e30, logits)

    k_eff = min(int(top_k), num_experts if allowed_experts is None else len(allowed_experts))
    # Stable top-k selection (descending logit, ascending eid tie-break)
    topk_idx = np.zeros((x.shape[0], k_eff), dtype=np.int64)
    topk_w = np.zeros((x.shape[0], k_eff), dtype=np.float64)
    for row in range(x.shape[0]):
        order = sorted(range(num_experts), key=lambda e: (-float(logits[row, e]), e))[:k_eff]
        sel_logits = np.array([logits[row, e] for e in order], dtype=np.float64)
        shifted = sel_logits - np.max(sel_logits)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps)
        topk_idx[row] = order
        topk_w[row] = probs

    out = np.zeros_like(x, dtype=np.float64)

    # Check if packed 3D expert tensors exist for this layer
    packed_gu = f"{prefix_mlp}experts.gate_up_proj"
    packed_dn = f"{prefix_mlp}experts.down_proj"
    is_packed = packed_gu in index.entries and packed_dn in index.entries

    if is_packed:
        gu_all = index.read_array(packed_gu).astype(np.float64)
        dn_all = index.read_array(packed_dn).astype(np.float64)
        half = gu_all.shape[1] // 2
        for eid in np.unique(topk_idx):
            e_int = int(eid)
            pos_rows, pos_slots = np.where(topk_idx == e_int)
            inp = x[pos_rows]
            gu = inp @ gu_all[e_int].T
            gate_v, up_v = gu[:, :half], gu[:, half:]
            y = (_silu_np(gate_v) * up_v) @ dn_all[e_int].T
            out[pos_rows] += y * topk_w[pos_rows, pos_slots, None]
    else:
        for eid in np.unique(topk_idx):
            e_int = int(eid)
            pos_rows, pos_slots = np.where(topk_idx == e_int)
            inp = x[pos_rows]
            w_g = index.read_array(f"{prefix_mlp}experts.{e_int}.gate_proj.weight").astype(np.float64)
            w_u = index.read_array(f"{prefix_mlp}experts.{e_int}.up_proj.weight").astype(np.float64)
            w_d = index.read_array(f"{prefix_mlp}experts.{e_int}.down_proj.weight").astype(np.float64)
            y = (_silu_np(inp @ w_g.T) * (inp @ w_u.T)) @ w_d.T
            out[pos_rows] += y * topk_w[pos_rows, pos_slots, None]

    # Add shared expert if present
    sh_g = f"{prefix_mlp}shared_expert.gate_proj.weight"
    sh_u = f"{prefix_mlp}shared_expert.up_proj.weight"
    sh_d = f"{prefix_mlp}shared_expert.down_proj.weight"
    if sh_g in index.entries and sh_u in index.entries and sh_d in index.entries:
        wg = index.read_array(sh_g).astype(np.float64)
        wu = index.read_array(sh_u).astype(np.float64)
        wd = index.read_array(sh_d).astype(np.float64)
        out += (_silu_np(x @ wg.T) * (x @ wu.T)) @ wd.T

    return out, topk_idx


def verify_differential_output_equivalence(
    full_checkpoint_dir: Path | str,
    materialized_dir: Path | str,
    test_inputs: np.ndarray | None = None,
    top_k: int = 2,
    max_abs_tol: float = 1e-4,
    seed: int = 123,
) -> dict[str, Any]:
    """Verify ``< 1e-4`` max absolute output equivalence between masked full model and materialized sub-model."""
    full_idx = ZeroMmapSafeTensorsIndex(Path(full_checkpoint_dir))
    mat_idx = ZeroMmapSafeTensorsIndex(Path(materialized_dir))

    manifest_path = Path(materialized_dir) / "materialization_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing materialization_manifest.json in {materialized_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected_by_layer = {int(k): [int(e) for e in v] for k, v in manifest["selected_experts_by_layer"].items()}
    id_map_by_layer = {
        int(l): {int(old_e): int(new_e) for old_e, new_e in m.items()}
        for l, m in manifest["expert_id_map"].items()
    }

    # Determine hidden size from first router weight
    first_router = next(
        e for n, e in full_idx.entries.items() if ROUTER_TENSOR_RE.match(n) and n.endswith(".weight")
    )
    d_model = first_router.shape[1]
    if test_inputs is None:
        rng = np.random.default_rng(seed)
        test_inputs = rng.standard_normal((16, d_model)).astype(np.float32)

    per_layer_results: list[dict[str, Any]] = []
    global_max_abs = 0.0
    global_all_passed = True

    for layer_idx in sorted(selected_by_layer.keys()):
        allowed = selected_by_layer[layer_idx]
        id_map = id_map_by_layer[layer_idx]

        y_full_masked, topk_full = _run_moe_layer_forward_pread(
            full_idx, layer_idx=layer_idx, hidden_states=test_inputs, top_k=top_k, allowed_experts=allowed
        )
        y_mat, topk_mat = _run_moe_layer_forward_pread(
            mat_idx, layer_idx=layer_idx, hidden_states=test_inputs, top_k=top_k, allowed_experts=None
        )

        diff = np.abs(y_full_masked - y_mat)
        max_abs = float(np.max(diff))
        mean_abs = float(np.mean(diff))
        denom = float(np.linalg.norm(y_full_masked) * np.linalg.norm(y_mat)) + 1e-12
        cos_sim = float(np.sum(y_full_masked * y_mat) / denom)

        # Remap old IDs in topk_full to [0..k-1] and check exact routing match!
        remapped_full = np.vectorize(lambda eid: id_map[int(eid)])(topk_full)
        top1_match = float(np.mean(remapped_full[:, 0] == topk_mat[:, 0]))
        topk_exact_match = float(np.mean(np.all(remapped_full == topk_mat, axis=-1)))

        layer_pass = (max_abs < max_abs_tol) and (topk_exact_match == 1.0)
        global_max_abs = max(global_max_abs, max_abs)
        global_all_passed = global_all_passed and layer_pass

        per_layer_results.append(
            {
                "layer_idx": layer_idx,
                "max_abs_error": max_abs,
                "mean_abs_error": mean_abs,
                "cosine_similarity": round(cos_sim, 10),
                "routing_top1_exact_match_rate": round(top1_match, 6),
                "routing_topk_exact_match_rate": round(topk_exact_match, 6),
                "passed": bool(layer_pass),
            }
        )

    return {
        "schema": SCHEMA_EQUIVALENCE_REPORT,
        "verified_at_et": format_et(),
        "passed": bool(global_all_passed),
        "max_abs_tol": float(max_abs_tol),
        "global_max_abs_error": global_max_abs,
        "num_test_tokens": int(test_inputs.shape[0]),
        "per_layer": per_layer_results,
    }


# ---------------------------------------------------------------------------
# 7. Local GPU-0 Deployment Spec Generator
# ---------------------------------------------------------------------------


def generate_gpu0_deployment_spec(
    materialization_manifest: Mapping[str, Any],
    savings_estimate: Mapping[str, Any],
    model_id: str = "emo-14b-rust-math-submodel",
    gpu_name: str = "RTX 5090 (GPU-0)",
    gpu_vram_gb: float = 32.0,
    host: str = "127.0.0.1",
    port: int = 8015,
    max_model_len: int = 16384,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Generate a ready-to-launch local GPU-0 serving & fusen_router deployment spec."""
    sub_vram = float(savings_estimate["submodel_vram_gb"])
    fits = sub_vram + 1.5 <= gpu_vram_gb
    gpu_mem_util = min(0.92, max(0.50, round((sub_vram + 8.0) / max(gpu_vram_gb, 1.0), 2)))
    recommended_quant = "bf16" if sub_vram <= gpu_vram_gb * 0.60 else "fp8"

    spec: dict[str, Any] = {
        "schema": SCHEMA_GPU0_DEPLOYMENT,
        "generated_at_et": format_et(),
        "generated_at_et_iso": format_et_iso(),
        "model_id": model_id,
        "domain_label": materialization_manifest.get("domain_label", "custom"),
        "checkpoint_dir": materialization_manifest.get("output_dir"),
        "checkpoint_sha256": materialization_manifest.get("output_safetensors_sha256"),
        "hardware_target": {
            "device": "cuda:0",
            "gpu_name": gpu_name,
            "gpu_vram_gb": float(gpu_vram_gb),
            "tensor_parallel_size": 1,
            "fits_gpu0": bool(fits),
        },
        "serving_config": {
            "engine": "vllm_or_sglang_moe",
            "host": host,
            "port": int(port),
            "dtype": recommended_quant,
            "max_model_len": int(max_model_len),
            "gpu_memory_utilization": gpu_mem_util,
            "enable_prefix_caching": True,
            "enforce_eager": False,
            "num_experts": int(materialization_manifest.get("materialized_num_experts", 16)),
        },
        "vram_and_bandwidth": {
            "submodel_vram_gb": sub_vram,
            "vram_saved_gb": float(savings_estimate["vram_saved_gb"]),
            "kv_cache_headroom_gb": float(savings_estimate["kv_cache_headroom_submodel_gb"]),
            "est_batched_decode_speedup_x": float(savings_estimate["est_batched_decode_speedup_x"]),
        },
        "fusen_router_registration": {
            "tier": "specialist_gpu0_emo",
            "endpoint": f"http://{host}:{port}/v1",
            "route_domains": [materialization_manifest.get("domain_label", "custom")],
            "healthcheck_url": f"http://{host}:{port}/health",
        },
    }
    digest = hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    spec["spec_sha256"] = f"sha256:{digest}"

    if out_path is not None:
        _atomic_write_json(Path(out_path), spec)
    return spec


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave 15: Zero-mmap os.pread EMO Sub-Model Materializer & Savings Estimator."
    )
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--total-experts", type=int, default=128)
    parser.add_argument("--kept-experts", type=int, default=16)
    args = parser.parse_args(list(argv) if argv is not None else None)

    est = estimate_submodel_savings(
        total_experts=args.total_experts,
        kept_experts=args.kept_experts,
    )
    print(json.dumps(est, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
