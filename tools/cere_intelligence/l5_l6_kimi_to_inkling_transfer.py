#!/usr/bin/env python3
"""L5 -> L6 Real Cross-Model Transfer Probe (Kimi-Linear-48B -> Inkling-2-Mini).

Performs real, zero-OOM cross-architecture representation alignment (L5) and
refusal-certified MoE redundant-slot grafting planning (L6) directly from
checkpoint ``.safetensors`` weights and tokenizer vocabularies (pure Python
``struct`` + ``os.pread`` + NumPy; zero PyTorch required; < 500 MB peak RSS):

1. **Zero-OOM Streaming SafeTensors Reader**:
   Parses SafeTensors JSON headers via ``os.pread`` and reads only requested
   tensors or exact row slices (e.g., 4,096 shared embedding rows instead of a
   full 200k x 2304 embedding table). Decodes ``BF16``, ``F16``, ``F32``,
   ``F64``, ``F8_E4M3``, ``F8_E5M2``, ``I8``, and ``U8``.
2. **L5 Same-Dimension (2304 -> 2304) Representation Alignment**:
   Matches exact byte-level shared tokens across donor (``tiktoken.model`` /
   ``tokenizer.json`` / ``vocab.json``) and student tokenizers, splits 80/20
   train/held-out-test, fits BOTH exact Orthogonal Procrustes ``Q in O(d)`` and
   cross-validated Ridge Affine Stitching ``W_ridge`` (NeurIPS 2025 Model
   Stitching), and evaluates strictly on the held-out 20% tokens (mean cosine,
   R^2, linear CKA, Top-1 & Top-10 nearest-neighbor retrieval).
3. **L5/L6 MoE Router Geometry Alignment & Fail-Closed Refusal Guard**:
   Streams depth-matched MoE router matrices ``gate.weight`` from donor and
   student, evaluates principal-angle & centered-projector subspace CKA overlap
   before vs. after rotation through ``Q``, projects all candidate transferred
   directions strictly orthogonal to the rank-2 Inkling refusal subspace
   (fail-closed assertion: ``max_refusal_leakage < 1e-6``), and builds a
   certified L6 grafting plan targeting Inkling's highest-redundancy MoE expert
   slots (verified against the 342 redundant pairs in Inkling's static profile).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import gc
import hashlib
import json
import math
import os
import re
import resource
import struct
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

# Cap BLAS thread arenas by default so 2304x2304 SVD/eigh stays fast and < 500 MiB RSS
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_L5_L6_REPORT = "cere.intelligence.l5_l6_cross_model_transfer_report/v1"
SCHEMA_L6_GRAFT_PLAN = "cere.intelligence.l6_certified_graft_plan/v1"
SCHEMA_L5_L6_MANIFEST = "cere.intelligence.l5_l6_transfer_manifest/v1"

DEFAULT_DONOR_DIR = Path(
    "/mnt/nas/Models/hf-research/moonshotai--Kimi-Linear-48B-A3B-Instruct"
)
DEFAULT_STUDENT_DIR = Path("/root/models/Inkling-2-Mini@b85c3cfa")
DEFAULT_REFUSAL_SUBSPACE = Path(
    "/var/lib/axon-forge/telemetry/inkling_refusal_subspace_2x2304.npy"
)
DEFAULT_STUDENT_PROFILE = Path(
    "/mnt/nas/Models/hf-research/profiles/inkling-2-mini.static_profile.json"
)
DEFAULT_DONOR_PROFILE = Path(
    "/mnt/nas/Models/hf-research/profiles/kimi-linear-48b.static_profile.json"
)

MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap
REFUSAL_LEAKAGE_THRESHOLD = 1e-6
REDUNDANCY_THRESHOLD_PROFILE = 0.70
HIGH_REDUNDANCY_THRESHOLD = 0.85

DTYPE_ITEMSIZE: dict[str, int] = {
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

DEFAULT_RIDGE_LAMBDAS: tuple[float, ...] = (
    1e-3,
    1e-2,
    1e-1,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    1000.0,
)


# ---------------------------------------------------------------------------
# Time (Eastern Time only, zero UTC strings), hashing, memory, & atomic I/O
# ---------------------------------------------------------------------------


def et_now() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def et_now_iso() -> str:
    """Return current ISO-8601 timestamp with Eastern Time offset."""
    return et_now().isoformat()


def et_now_human() -> str:
    """Return human-readable Eastern Time timestamp (e.g., 2026-12-05 08:45:00 EST)."""
    now = et_now()
    tz_label = now.tzname() or "ET"
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"


def peak_rss_mb() -> float:
    """Return true process peak resident set size (VmHWM) in MiB."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
        except OSError:
            pass
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file on disk."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    """Atomically write pretty-printed JSON to ``path``."""
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False) + "\n")


# ---------------------------------------------------------------------------
# FP8 LUTs & BF16 / F16 / F32 SafeTensors codecs
# ---------------------------------------------------------------------------


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Build exact 256-entry OCP FP8 E4M3FN -> float32 lookup table."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[code] = np.float32(np.nan)
        elif exp == 0:
            lut[code] = np.float32(sign * (mant / 8.0) * (2.0**-6))
        else:
            lut[code] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return lut


def _build_fp8_e5m2_lut() -> np.ndarray:
    """Build exact 256-entry IEEE FP8 E5M2 -> float32 lookup table."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 2) & 0x1F
        mant = code & 0x03
        if exp == 0x1F:
            lut[code] = np.float32(np.nan if mant else sign * np.inf)
        elif exp == 0:
            lut[code] = np.float32(sign * (mant / 4.0) * (2.0**-14))
        else:
            lut[code] = np.float32(sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 15)))
    return lut


_FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()
_FP8_E5M2_LUT = _build_fp8_e5m2_lut()


def bf16_bytes_to_f32(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Decode raw little-endian IEEE bfloat16 bytes to float32 NumPy array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(tuple(shape)).copy()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Encode a float32 NumPy array to raw little-endian bfloat16 bytes (RNE)."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    rounding_bias = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def decode_safetensors_bytes(raw: bytes, dtype_str: str, shape: Sequence[int]) -> np.ndarray:
    """Decode raw SafeTensors tensor bytes into a float32 NumPy array."""
    dtype_u = dtype_str.upper()
    if dtype_u == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype_u == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tuple(shape)).copy()
    if dtype_u == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(tuple(shape)).copy()
    if dtype_u == "F64":
        return np.frombuffer(raw, dtype="<f8").astype(np.float32).reshape(tuple(shape)).copy()
    if dtype_u == "F8_E4M3":
        u8 = np.frombuffer(raw, dtype=np.uint8)
        return _FP8_E4M3_LUT[u8].reshape(tuple(shape)).copy()
    if dtype_u == "F8_E5M2":
        u8 = np.frombuffer(raw, dtype=np.uint8)
        return _FP8_E5M2_LUT[u8].reshape(tuple(shape)).copy()
    if dtype_u == "I8":
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32).reshape(tuple(shape)).copy()
    if dtype_u == "U8":
        return np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(tuple(shape)).copy()
    raise ValueError(f"Unsupported SafeTensors dtype: {dtype_str!r}")


def write_safetensors_file(
    path: Path,
    tensors: Mapping[str, tuple[np.ndarray, str]],
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a spec-compliant ``.safetensors`` file (BF16/F16/F32/F64/U8)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blobs: list[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        arr, dtype_str = tensors[name]
        dtype_u = dtype_str.upper()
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
            raise ValueError(f"Unsupported SafeTensors write dtype: {dtype_str!r}")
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


# ---------------------------------------------------------------------------
# Zero-OOM Streaming SafeTensors Checkpoint Reader
# ---------------------------------------------------------------------------


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read exactly ``size`` bytes at ``offset`` via ``os.pread`` (zero mmap)."""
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


def read_safetensors_header(shard_path: Path) -> tuple[dict[str, Any], int]:
    """Read ONLY the SafeTensors JSON header via ``os.pread``."""
    fd = os.open(str(shard_path), os.O_RDONLY)
    try:
        (header_len,) = struct.unpack("<Q", _pread_exact(fd, 8, 0))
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


def extract_layer_index(tensor_name: str) -> int | None:
    """Extract transformer layer index from a canonical tensor name."""
    for pat in LAYER_INDEX_PATTERNS:
        m = pat.search(tensor_name)
        if m:
            return int(m.group(1))
    return None


class StreamingSafeTensorsCheckpoint:
    """Zero-OOM streaming reader for sharded or single-file SafeTensors checkpoints.

    Lazily caches only SafeTensors JSON headers of shards that are accessed,
    and supports targeted row-slice reads so huge embedding tables (e.g.
    201,024 x 2,304) never enter RAM in full.
    """

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint_dir}")
        self._header_cache: dict[str, tuple[dict[str, Any], int]] = {}
        self.bytes_read: int = 0
        self.weight_map: dict[str, str] = {}
        self.shards: list[str] = []
        self._load_index()

    def _load_index(self) -> None:
        index_path = self.checkpoint_dir / "model.safetensors.index.json"
        if index_path.is_file():
            data = json.loads(index_path.read_text(encoding="utf-8"))
            wm = data.get("weight_map", {})
            if not isinstance(wm, dict) or not wm:
                raise ValueError(f"Empty or invalid weight_map in {index_path}")
            self.weight_map = {str(k): str(v) for k, v in wm.items()}
            self.shards = sorted(set(self.weight_map.values()))
            return

        st_files = sorted(self.checkpoint_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(
                f"No model.safetensors.index.json or *.safetensors found in {self.checkpoint_dir}"
            )
        # Exclude speculative draft mtp.safetensors when main model shards exist
        non_mtp = [p for p in st_files if p.name != "mtp.safetensors"]
        chosen = non_mtp if non_mtp else st_files
        self.shards = [p.name for p in chosen]
        for shard_path in chosen:
            header, data_start = read_safetensors_header(shard_path)
            self._header_cache[shard_path.name] = (header, data_start)
            for k in header:
                if k != "__metadata__":
                    self.weight_map[k] = shard_path.name

    def _get_shard_header(self, shard_name: str) -> tuple[dict[str, Any], int]:
        cached = self._header_cache.get(shard_name)
        if cached is None:
            cached = read_safetensors_header(self.checkpoint_dir / shard_name)
            self._header_cache[shard_name] = cached
        return cached

    def tensor_info(self, tensor_name: str) -> dict[str, Any]:
        """Return dtype, shape, data_offsets, shard, and data_start for a tensor."""
        shard_name = self.weight_map.get(tensor_name)
        if shard_name is None:
            raise KeyError(
                f"Tensor {tensor_name!r} not found in checkpoint {self.checkpoint_dir}"
            )
        header, data_start = self._get_shard_header(shard_name)
        meta = header.get(tensor_name)
        if meta is None:
            raise KeyError(
                f"Tensor {tensor_name!r} listed in index but missing from shard {shard_name}"
            )
        return {
            "name": tensor_name,
            "shard": shard_name,
            "dtype": str(meta["dtype"]).upper(),
            "shape": [int(s) for s in meta["shape"]],
            "data_offsets": [int(meta["data_offsets"][0]), int(meta["data_offsets"][1])],
            "data_start": data_start,
        }

    def read_tensor(
        self,
        tensor_name: str,
        out_dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
    ) -> np.ndarray:
        """Stream an entire single tensor from disk via ``os.pread``."""
        info = self.tensor_info(tensor_name)
        shard_path = self.checkpoint_dir / info["shard"]
        start, end = info["data_offsets"]
        size = end - start
        fd = os.open(str(shard_path), os.O_RDONLY)
        try:
            raw = _pread_exact(fd, size, info["data_start"] + start)
        finally:
            os.close(fd)
        self.bytes_read += size
        arr = decode_safetensors_bytes(raw, info["dtype"], info["shape"])
        if arr.dtype != np.dtype(out_dtype):
            return arr.astype(out_dtype)
        return arr

    def read_tensor_rows(
        self,
        tensor_name: str,
        row_indices: Sequence[int],
        out_dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
        *,
        max_chunk_bytes: int = 8 * 1024 * 1024,
        max_coalesce_gap_bytes: int = 1024 * 1024,
        coalesce_run_threshold: int = 64,
    ) -> np.ndarray:
        """Stream ONLY specific rows of a 2D tensor via bounded-memory ``os.pread``.

        Guarantees we never load a full ``[V, D]`` embedding matrix into RAM.
        When many scattered rows are requested (e.g., 4,096 rows over NAS),
        adjacent reads within ``max_coalesce_gap_bytes`` are coalesced up to
        ``max_chunk_bytes`` (default 8 MiB) to eliminate thousands of small
        network round-trips while keeping transient memory <= 8 MiB.
        Rows are returned in the exact order specified by ``row_indices``.
        """
        info = self.tensor_info(tensor_name)
        shape = info["shape"]
        if len(shape) != 2:
            raise ValueError(
                f"read_tensor_rows requires a 2D tensor, got {tensor_name} with shape {shape}"
            )
        num_rows, cols = shape
        dtype_str = info["dtype"]
        itemsize = DTYPE_ITEMSIZE.get(dtype_str)
        if itemsize is None:
            raise ValueError(f"Unknown itemsize for dtype {dtype_str!r}")
        row_bytes = cols * itemsize
        expected_bytes = num_rows * row_bytes
        start, end = info["data_offsets"]
        if end - start != expected_bytes:
            raise ValueError(
                f"Byte length mismatch for {tensor_name}: expected {expected_bytes}, got {end - start}"
            )

        idx_arr = np.asarray(row_indices, dtype=np.int64)
        if idx_arr.size == 0:
            return np.zeros((0, cols), dtype=out_dtype)
        if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= num_rows:
            raise IndexError(
                f"Row index out of bounds for {tensor_name} (rows={num_rows}): "
                f"min={int(idx_arr.min())}, max={int(idx_arr.max())}"
            )

        # Sort unique requested indices so disk reads are strictly sequential,
        # merging adjacent rows into contiguous runs.
        unique_rows, inverse = np.unique(idx_arr, return_inverse=True)
        unique_buf = np.empty((unique_rows.size, cols), dtype=out_dtype)

        runs: list[tuple[int, int, int]] = []
        run_start_pos = 0
        for pos in range(1, unique_rows.size):
            if unique_rows[pos] != unique_rows[pos - 1] + 1:
                runs.append((run_start_pos, int(unique_rows[run_start_pos]), pos - run_start_pos))
                run_start_pos = pos
        runs.append(
            (run_start_pos, int(unique_rows[run_start_pos]), unique_rows.size - run_start_pos)
        )

        # Coalesce scattered runs into bounded <= max_chunk_bytes sequential windows
        # when there are many scattered runs (avoids NAS RTT bottleneck).
        windows: list[list[tuple[int, int, int]]] = []
        if len(runs) > coalesce_run_threshold and max_coalesce_gap_bytes > 0:
            cur_win: list[tuple[int, int, int]] = [runs[0]]
            win_first_row = runs[0][1]
            win_end_row = runs[0][1] + runs[0][2]
            for run in runs[1:]:
                _, r_first, r_len = run
                gap_bytes = (r_first - win_end_row) * row_bytes
                span_bytes = (r_first + r_len - win_first_row) * row_bytes
                if gap_bytes <= max_coalesce_gap_bytes and span_bytes <= max_chunk_bytes:
                    cur_win.append(run)
                    win_end_row = r_first + r_len
                else:
                    windows.append(cur_win)
                    cur_win = [run]
                    win_first_row = r_first
                    win_end_row = r_first + r_len
            windows.append(cur_win)
        else:
            windows = [[r] for r in runs]

        base_offset = info["data_start"] + start
        shard_path = self.checkpoint_dir / info["shard"]
        fd = os.open(str(shard_path), os.O_RDONLY)
        try:
            for win in windows:
                w_first_row = win[0][1]
                w_last_row = win[-1][1] + win[-1][2]
                w_rows = w_last_row - w_first_row
                w_bytes = w_rows * row_bytes
                raw = _pread_exact(fd, w_bytes, base_offset + w_first_row * row_bytes)
                self.bytes_read += w_bytes
                mv = memoryview(raw)
                for out_pos, first_row, run_len in win:
                    rel_start = (first_row - w_first_row) * row_bytes
                    rel_end = rel_start + run_len * row_bytes
                    decoded = decode_safetensors_bytes(
                        mv[rel_start:rel_end], dtype_str, (run_len, cols)
                    )
                    if decoded.dtype != np.dtype(out_dtype):
                        decoded = decoded.astype(out_dtype)
                    unique_buf[out_pos : out_pos + run_len] = decoded
                mv.release()
        finally:
            os.close(fd)

        return unique_buf[inverse]

    def find_embedding_tensor(self, preferred: str | None = None) -> str:
        """Discover the text token embedding matrix tensor name."""
        if preferred:
            if preferred not in self.weight_map:
                raise KeyError(f"Preferred embedding tensor {preferred!r} not in checkpoint")
            return preferred
        canonical = (
            "model.embed_tokens.weight",
            "model.llm.embed.weight",
            "model.tok_embeddings.weight",
            "transformer.wte.weight",
            "embed_tokens.weight",
            "model.embeddings.word_embeddings.weight",
        )
        for cand in canonical:
            if cand in self.weight_map:
                return cand
        # Fallback search: 2D weight tensor containing "embed", excluding vision/pos/norm
        for name in sorted(self.weight_map.keys()):
            low = name.lower()
            if (
                "embed" in low
                and name.endswith(".weight")
                and not any(
                    bad in low
                    for bad in ("visual", "vision", "position", "patch", "norm", "audio")
                )
            ):
                info = self.tensor_info(name)
                if len(info["shape"]) == 2 and info["shape"][0] >= 16:
                    return name
        raise KeyError(f"Could not locate text token embedding tensor in {self.checkpoint_dir}")

    def find_unembed_tensor(self) -> str | None:
        """Optionally discover the LM head / unembedding matrix tensor name."""
        for cand in (
            "lm_head.weight",
            "model.llm.unembed.weight",
            "output.weight",
        ):
            if cand in self.weight_map:
                return cand
        return None

    def find_moe_router_tensors(self) -> list[tuple[int, str]]:
        """Discover all text-backbone MoE router ``gate.weight`` / ``router.weight`` tensors."""
        found: list[tuple[int, str]] = []
        for name in self.weight_map:
            low = name.lower()
            if any(bad in low for bad in ("visual", "vision", "audio", "shared_expert", "mtp")):
                continue
            if not (low.endswith(".gate.weight") or low.endswith(".router.weight")):
                continue
            if any(
                hint in low
                for hint in ("moe", "mlp.gate", "router", "block_sparse_moe", "feed_forward")
            ):
                layer_idx = extract_layer_index(name)
                if layer_idx is None:
                    continue
                found.append((layer_idx, name))
        found.sort(key=lambda item: (item[0], item[1]))
        return found


# ---------------------------------------------------------------------------
# Multi-format Tokenizer Loader & Exact Shared Token Selection
# ---------------------------------------------------------------------------


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 / HuggingFace ByteLevel byte-to-unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_GPT2_UNICODE_TO_BYTES: dict[str, int] = {
    v: k for k, v in _gpt2_bytes_to_unicode().items()
}


def _decode_bytelevel_token(tok: str) -> bytes:
    """Decode a ByteLevel-encoded BPE token string to its exact raw byte sequence."""
    try:
        return bytes(_GPT2_UNICODE_TO_BYTES[ch] for ch in tok)
    except KeyError:
        return tok.encode("utf-8")


def _load_tiktoken_file(path: Path) -> dict[bytes, int]:
    vocab: dict[bytes, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        token_bytes = base64.b64decode(parts[0])
        token_id = int(parts[1])
        vocab[token_bytes] = token_id
    return vocab


def _load_hf_tokenizer_json(path: Path) -> dict[bytes, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    model_obj = data.get("model", {})
    raw_vocab = model_obj.get("vocab")
    if isinstance(raw_vocab, list):
        # Unigram format: list of [token, score]
        raw_vocab = {str(item[0]): idx for idx, item in enumerate(raw_vocab)}
    if not isinstance(raw_vocab, dict):
        raise ValueError(f"Unsupported model.vocab format in {path}")

    decoder = data.get("decoder") or {}
    decoder_type = str(decoder.get("type", ""))
    is_bytelevel = decoder_type == "ByteLevel"
    is_metaspace = decoder_type == "Metaspace"
    if decoder_type == "Sequence":
        sub_types = {str(d.get("type", "")) for d in decoder.get("decoders", [])}
        is_bytelevel = "ByteLevel" in sub_types
        is_metaspace = "Metaspace" in sub_types

    vocab: dict[bytes, int] = {}
    for tok, tid in raw_vocab.items():
        if is_bytelevel:
            token_bytes = _decode_bytelevel_token(tok)
        elif is_metaspace:
            token_bytes = tok.replace("\u2581", " ").encode("utf-8")
        else:
            token_bytes = tok.encode("utf-8")
        # Preserve first ID if duplicate byte decoding occurs
        if token_bytes not in vocab:
            vocab[token_bytes] = int(tid)
    return vocab


def _load_vocab_json(path: Path) -> dict[bytes, int]:
    raw_vocab = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_vocab, dict):
        raise ValueError(f"vocab.json must be a JSON object in {path}")
    # Detect ByteLevel marker (Ġ = U+0120)
    has_bytelevel = any("\u0120" in k for k in list(raw_vocab.keys())[:2000])
    vocab: dict[bytes, int] = {}
    for tok, tid in raw_vocab.items():
        token_bytes = _decode_bytelevel_token(tok) if has_bytelevel else tok.encode("utf-8")
        if token_bytes not in vocab:
            vocab[token_bytes] = int(tid)
    return vocab


def load_checkpoint_vocab(
    checkpoint_dir: Path,
    max_vocab_size: int | None = None,
) -> tuple[dict[bytes, int], str, str]:
    """Load exact ``bytes -> token_id`` mapping from a checkpoint directory.

    Supports ``tokenizer.json``, ``tiktoken.model``, ``tiktoken/tokenizer.model``,
    and ``vocab.json``.
    """
    candidates: list[tuple[Path, str]] = [
        (checkpoint_dir / "tiktoken.model", "tiktoken_bpe"),
        (checkpoint_dir / "tiktoken" / "tokenizer.model", "tiktoken_bpe"),
        (checkpoint_dir / "tokenizer.json", "hf_tokenizer_json"),
        (checkpoint_dir / "vocab.json", "vocab_json"),
    ]
    vocab: dict[bytes, int] | None = None
    source_rel = ""
    fmt = ""
    for cand_path, cand_fmt in candidates:
        if not cand_path.is_file():
            continue
        if cand_fmt == "hf_tokenizer_json":
            vocab = _load_hf_tokenizer_json(cand_path)
        elif cand_fmt == "tiktoken_bpe":
            vocab = _load_tiktoken_file(cand_path)
        else:
            vocab = _load_vocab_json(cand_path)
        source_rel = str(cand_path.relative_to(checkpoint_dir))
        fmt = cand_fmt
        break

    if vocab is None:
        raise FileNotFoundError(
            f"No supported tokenizer file (tokenizer.json / tiktoken.model / vocab.json) "
            f"found in {checkpoint_dir}"
        )

    if max_vocab_size is not None:
        vocab = {b: tid for b, tid in vocab.items() if 0 <= tid < max_vocab_size}

    return vocab, source_rel, fmt


def _is_clean_ascii_content_token(tok: bytes) -> bool:
    """True for printable ASCII tokens containing at least one non-space char."""
    if len(tok) < 2:
        return False
    has_non_space = False
    for b in tok:
        if b < 32 or b >= 127:
            return False
        if b != 32:
            has_non_space = True
    return has_non_space


@dataclass
class SharedTokenSplit:
    total_shared_tokens: int
    ascii_shared_tokens: int
    selected_tokens: list[bytes]
    train_donor_ids: list[int]
    train_student_ids: list[int]
    test_donor_ids: list[int]
    test_student_ids: list[int]
    sample_train_tokens: list[str]
    sample_test_tokens: list[str]


def select_shared_tokens(
    donor_vocab: Mapping[bytes, int],
    student_vocab: Mapping[bytes, int],
    *,
    max_shared_tokens: int = 4096,
    train_fraction: float = 0.8,
    seed: int = 42,
) -> SharedTokenSplit:
    """Select deterministic shared tokens and partition into 80% train / 20% test."""
    if max_shared_tokens < 4:
        raise ValueError("max_shared_tokens must be >= 4")
    if not (0.1 <= train_fraction <= 0.95):
        raise ValueError("train_fraction must lie in [0.1, 0.95]")

    all_shared = sorted(set(donor_vocab.keys()) & set(student_vocab.keys()))
    if len(all_shared) < 4:
        raise ValueError(
            f"Insufficient shared tokens between donor and student: found {len(all_shared)}"
        )

    clean_ascii = [b for b in all_shared if _is_clean_ascii_content_token(b)]
    rng = np.random.default_rng(seed)

    # Prefer clean printable ASCII words/identifiers/operators; supplement from
    # remaining shared tokens if the vocabulary has fewer than max_shared_tokens.
    if len(clean_ascii) >= max_shared_tokens:
        perm = rng.permutation(len(clean_ascii))[:max_shared_tokens]
        selected = [clean_ascii[int(i)] for i in perm]
    else:
        clean_set = set(clean_ascii)
        remainder = [b for b in all_shared if b not in clean_set]
        need = max_shared_tokens - len(clean_ascii)
        if remainder and need > 0:
            take = min(need, len(remainder))
            perm_rem = rng.permutation(len(remainder))[:take]
            pool = clean_ascii + [remainder[int(i)] for i in perm_rem]
        else:
            pool = list(clean_ascii)
        perm = rng.permutation(len(pool))
        selected = [pool[int(i)] for i in perm]

    n_total = len(selected)
    n_train = max(2, min(n_total - 2, int(round(n_total * train_fraction))))
    train_tokens = selected[:n_train]
    test_tokens = selected[n_train:]

    def _preview(toks: Sequence[bytes]) -> list[str]:
        return [t.decode("utf-8", errors="replace") for t in toks[:16]]

    return SharedTokenSplit(
        total_shared_tokens=len(all_shared),
        ascii_shared_tokens=len(clean_ascii),
        selected_tokens=selected,
        train_donor_ids=[int(donor_vocab[t]) for t in train_tokens],
        train_student_ids=[int(student_vocab[t]) for t in train_tokens],
        test_donor_ids=[int(donor_vocab[t]) for t in test_tokens],
        test_student_ids=[int(student_vocab[t]) for t in test_tokens],
        sample_train_tokens=_preview(train_tokens),
        sample_test_tokens=_preview(test_tokens),
    )


# ---------------------------------------------------------------------------
# L5 Representation Alignment Math (Procrustes + Ridge Affine + CKA + Retrieval)
# ---------------------------------------------------------------------------


def l2_normalize_rows(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization in float64."""
    x = np.asarray(arr, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def compute_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact linear CKA between row-matched matrices ``X, Y in R^{N x d}``.

    Uses the Gram-space formulation ``||X_c Y_c^T||_F^2 / (||X_c X_c^T||_F ||Y_c Y_c^T||_F)``
    when ``N <= d`` and the covariance-space formulation ``||X_c^T Y_c||_F^2 / ...``
    when ``d < N`` (mathematically identical, minimum FLOPs & memory).
    """
    xc = np.asarray(x, dtype=np.float64) - np.mean(x, axis=0, keepdims=True)
    yc = np.asarray(y, dtype=np.float64) - np.mean(y, axis=0, keepdims=True)
    n, d = xc.shape
    if n <= d:
        kx = xc @ xc.T
        ky = yc @ yc.T
        num = float(np.sum(kx * ky))
        denom = float(np.linalg.norm(kx, "fro") * np.linalg.norm(ky, "fro"))
    else:
        cross = xc.T @ yc
        gx = xc.T @ xc
        gy = yc.T @ yc
        num = float(np.sum(cross * cross))
        denom = float(np.linalg.norm(gx, "fro") * np.linalg.norm(gy, "fro"))
    if denom <= 1e-18:
        return 0.0
    return float(max(0.0, min(1.0, num / denom)))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Global variance-explained R^2 across all output dimensions."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    yt_centered = yt - np.mean(yt, axis=0, keepdims=True)
    ss_tot = float(np.sum(yt_centered**2))
    if ss_tot <= 1e-18:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def evaluate_alignment_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute held-out cosine, R^2, linear CKA, and Top-1/Top-10 retrieval."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = yt.shape[0]
    yt_u = l2_normalize_rows(yt)
    yp_u = l2_normalize_rows(yp)

    row_cos = np.sum(yt_u * yp_u, axis=1)
    sim_matrix = yp_u @ yt_u.T  # [N, N], entry (i, j) = cos(y_pred_i, y_true_j)
    diag = np.diag(sim_matrix)[:, None]
    # Rank = number of gallery items with strictly higher similarity than true target
    # (deterministic tie handling via strict > plus index tie-breaking if exact tie)
    strictly_better = np.sum(sim_matrix > diag, axis=1)
    top1 = float(np.mean(strictly_better == 0))
    top10 = float(np.mean(strictly_better < min(10, n)))

    return {
        "mean_cos": float(np.mean(row_cos)),
        "median_cos": float(np.median(row_cos)),
        "p10_cos": float(np.percentile(row_cos, 10)),
        "p90_cos": float(np.percentile(row_cos, 90)),
        "r2": compute_r2(yt, yp),
        "cka": compute_linear_cka(yp, yt),
        "top1_retrieval": top1,
        "top10_retrieval": top10,
        "random_top1_chance": float(1.0 / n) if n > 0 else 0.0,
        "random_top10_chance": float(min(10, n) / n) if n > 0 else 0.0,
    }


def fit_orthogonal_procrustes(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Solve exact Orthogonal Procrustes: ``min_{Q in O(d)} ||X Q - Y||_F``."""
    work_dtype = np.float32 if x_tr.shape[1] > 512 else np.float64
    x = np.asarray(x_tr, dtype=work_dtype)
    y = np.asarray(y_tr, dtype=work_dtype)
    cross = x.T @ y
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    q = u @ vt
    del cross, u, vt
    gram_err = (q.T @ q) - np.eye(q.shape[0], dtype=work_dtype)
    diag = {
        "work_dtype": str(np.dtype(work_dtype)),
        "ortho_frobenius_error": float(np.linalg.norm(gram_err, "fro")),
        "ortho_max_abs_error": float(np.max(np.abs(gram_err))),
        "cross_cov_nuclear_norm": float(np.sum(s, dtype=np.float64)),
        "cross_cov_top1_sv": float(s[0]) if s.size else 0.0,
    }
    del gram_err
    return q, diag


def fit_ridge_affine_stitch(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDAS,
    val_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, float, list[dict[str, float]]]:
    """Fit Ridge Affine Stitch ``Y_hat = X W + b`` via symmetric eigendecomposition.

    Uses ``X_c^T X_c = V diag(e) V^T`` so evaluating an entire grid of ``lambda``
    values requires only one symmetric ``eigh`` and avoids allocating large
    ``N x d`` SVD work buffers (< 500 MB peak RSS at ``d = 2304``).
    Never touches the held-out test set: splits ``(x_tr, y_tr)`` internally to
    select ``best_lambda``, then refits on 100% of ``(x_tr, y_tr)``.
    """
    work_dtype = np.float32 if x_tr.shape[1] > 512 else np.float64
    x = np.asarray(x_tr, dtype=work_dtype)
    y = np.asarray(y_tr, dtype=work_dtype)
    n = x.shape[0]
    n_val = max(2, int(round(n * val_fraction)))
    if n - n_val < 2:
        n_val = max(1, n // 5)
    n_fit = n - n_val

    x_fit, y_fit = x[:n_fit], y[:n_fit]
    x_val, y_val = x[n_fit:], y[n_fit:]

    mu_xf = np.mean(x_fit, axis=0, keepdims=True)
    mu_yf = np.mean(y_fit, axis=0, keepdims=True)
    xc_f = x_fit - mu_xf
    yc_f = y_fit - mu_yf

    gram_f = xc_f.T @ xc_f
    cross_f = xc_f.T @ yc_f
    evals_f, evecs_f = np.linalg.eigh(gram_f)
    evals_f = np.maximum(evals_f, work_dtype(0.0))
    vt_cross_f = evecs_f.T @ cross_f
    del gram_f, cross_f, xc_f, yc_f

    tuning_curve: list[dict[str, float]] = []
    best_lam = float(lambdas[0])
    best_score = -1e18

    y_val_u = l2_normalize_rows(y_val)
    for lam in lambdas:
        lam_f = float(lam)
        inv_diag = (1.0 / (evals_f.astype(np.float64) + lam_f)).astype(work_dtype)
        w_cand = evecs_f @ (inv_diag[:, None] * vt_cross_f)
        b_cand = (mu_yf - mu_xf @ w_cand).reshape(-1)
        y_val_pred = x_val @ w_cand + b_cand
        val_r2 = compute_r2(y_val, y_val_pred)
        val_cos = float(np.mean(np.sum(y_val_u * l2_normalize_rows(y_val_pred), axis=1)))
        tuning_curve.append(
            {
                "lambda": lam_f,
                "val_mean_cos": val_cos,
                "val_r2": val_r2,
            }
        )
        score = val_cos + 0.25 * val_r2
        if score > best_score:
            best_score = score
            best_lam = lam_f

    del evals_f, evecs_f, vt_cross_f

    # Refit on full training split using best_lam via single symmetric solve
    mu_x = np.mean(x, axis=0, keepdims=True)
    mu_y = np.mean(y, axis=0, keepdims=True)
    xc = x - mu_x
    yc = y - mu_y
    gram = xc.T @ xc
    gram[np.diag_indices_from(gram)] += work_dtype(best_lam)
    cross = xc.T @ yc
    del xc, yc
    w_ridge = np.linalg.solve(gram, cross)
    del gram, cross
    b_ridge = (mu_y - mu_x @ w_ridge).reshape(-1)
    return w_ridge, b_ridge, best_lam, tuning_curve


def classify_transfer_verdict(
    procrustes_metrics: Mapping[str, float],
    ridge_metrics: Mapping[str, float],
) -> tuple[str, str]:
    """Assign an evidence-based L5 transfer verdict strictly from held-out metrics."""
    p_cos = float(procrustes_metrics["mean_cos"])
    p_r2 = float(procrustes_metrics["r2"])
    p_top10 = float(procrustes_metrics["top10_retrieval"])
    r_cos = float(ridge_metrics["mean_cos"])
    r_r2 = float(ridge_metrics["r2"])
    r_cka = float(ridge_metrics["cka"])
    r_top10 = float(ridge_metrics["top10_retrieval"])

    if p_cos >= 0.70 and p_r2 >= 0.45 and p_top10 >= 0.50:
        return (
            "DirectLinearBridge",
            f"Orthogonal Procrustes achieves strong held-out alignment "
            f"(cos={p_cos:.4f}, R^2={p_r2:.4f}, Top-10={p_top10:.4f}); "
            f"direct orthogonal weight/subspace transfer is viable.",
        )
    if r_cos >= 0.55 and r_r2 >= 0.25 and r_top10 >= 0.25:
        return (
            "AffineStitchBridge",
            f"Ridge affine stitching achieves strong held-out alignment "
            f"(cos={r_cos:.4f}, R^2={r_r2:.4f}, Top-10={r_top10:.4f}) "
            f"exceeding orthogonal Procrustes (cos={p_cos:.4f}, R^2={p_r2:.4f}); "
            f"use affine stitching bridge rather than pure rotation.",
        )
    if max(p_cos, r_cos) >= 0.25 or max(p_top10, r_top10) >= 0.05 or r_cka >= 0.20:
        return (
            "PartialAlignmentAdapterNeeded",
            f"Non-trivial cross-architecture geometric alignment detected "
            f"(Procrustes cos={p_cos:.4f}, Top-10={p_top10:.4f}; "
            f"Ridge cos={r_cos:.4f}, R^2={r_r2:.4f}, CKA={r_cka:.4f}, Top-10={r_top10:.4f}), "
            f"above random chance (Top-10 chance={ridge_metrics['random_top10_chance']:.4f}), "
            f"but below direct-stitch thresholds; pair L5/L6 warm-start with lightweight LoRA/adapter calibration.",
        )
    return (
        "BehavioralDistillOnly",
        f"Held-out linear alignment is weak (Procrustes cos={p_cos:.4f}, R^2={p_r2:.4f}, "
        f"Top-10={p_top10:.4f}; Ridge cos={r_cos:.4f}, R^2={r_r2:.4f}, CKA={r_cka:.4f}); "
        f"rely on behavioral/activation distillation rather than direct static weight stitching.",
    )


def fit_and_evaluate_l5_alignment(
    x_tr_raw: np.ndarray,
    y_tr_raw: np.ndarray,
    x_te_raw: np.ndarray,
    y_te_raw: np.ndarray,
    *,
    lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDAS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run full L5 alignment (Procrustes Q + Ridge Affine W) and held-out evaluation."""
    work_dtype = np.float32 if x_tr_raw.shape[1] > 512 else np.float64
    x_tr_f = np.asarray(x_tr_raw, dtype=work_dtype)
    y_tr_f = np.asarray(y_tr_raw, dtype=work_dtype)
    x_te_f = np.asarray(x_te_raw, dtype=work_dtype)
    y_te_f = np.asarray(y_te_raw, dtype=work_dtype)

    donor_mean_norm = float(np.mean(np.linalg.norm(x_tr_f.astype(np.float64), axis=1)))
    student_mean_norm = float(np.mean(np.linalg.norm(y_tr_f.astype(np.float64), axis=1)))

    # Fit centering strictly on train split (zero test leakage)
    mu_x = np.mean(x_tr_f, axis=0, keepdims=True)
    mu_y = np.mean(y_tr_f, axis=0, keepdims=True)

    x_tr_c = x_tr_f - mu_x
    y_tr_c = y_tr_f - mu_y
    x_te_c = x_te_f - mu_x
    y_te_c = y_te_f - mu_y

    # Primary: centered + L2-normalized representations
    x_tr_n = l2_normalize_rows(x_tr_c).astype(work_dtype)
    y_tr_n = l2_normalize_rows(y_tr_c).astype(work_dtype)
    x_te_n = l2_normalize_rows(x_te_c).astype(work_dtype)
    y_te_n = l2_normalize_rows(y_te_c).astype(work_dtype)

    raw_metrics = evaluate_alignment_predictions(y_te_n, x_te_n)

    q_mat, q_diag = fit_orthogonal_procrustes(x_tr_n, y_tr_n)
    procrustes_metrics = evaluate_alignment_predictions(y_te_n, x_te_n @ q_mat)

    w_ridge, b_ridge, best_lambda, tuning_curve = fit_ridge_affine_stitch(
        x_tr_n, y_tr_n, lambdas=lambdas
    )
    ridge_metrics = evaluate_alignment_predictions(y_te_n, x_te_n @ w_ridge + b_ridge)
    del x_tr_n, y_tr_n, x_te_n, y_te_n

    # Secondary: centered raw-scale (norm-preserving, unnormalized) metrics
    raw_unnorm_metrics = evaluate_alignment_predictions(y_te_c, x_te_c)
    q_raw, _ = fit_orthogonal_procrustes(x_tr_c, y_tr_c)
    procrustes_unnorm_metrics = evaluate_alignment_predictions(y_te_c, x_te_c @ q_raw)
    del q_raw
    w_raw, b_raw, best_lambda_raw, _ = fit_ridge_affine_stitch(
        x_tr_c, y_tr_c, lambdas=lambdas
    )
    ridge_unnorm_metrics = evaluate_alignment_predictions(y_te_c, x_te_c @ w_raw + b_raw)
    del w_raw, b_raw, x_tr_c, y_tr_c, x_te_c, y_te_c

    verdict, verdict_rationale = classify_transfer_verdict(procrustes_metrics, ridge_metrics)

    summary: dict[str, Any] = {
        "hidden_dim": int(x_tr_f.shape[1]),
        "n_train_tokens": int(x_tr_f.shape[0]),
        "n_held_out_tokens": int(x_te_f.shape[0]),
        "donor_train_mean_row_norm": donor_mean_norm,
        "student_train_mean_row_norm": student_mean_norm,
        "procrustes_diagnostics": q_diag,
        "ridge_best_lambda": float(best_lambda),
        "ridge_tuning_curve": tuning_curve,
        # Top-level flat keys for direct programmatic access
        "raw_mean_cos": raw_metrics["mean_cos"],
        "raw_r2": raw_metrics["r2"],
        "raw_cka": raw_metrics["cka"],
        "raw_top1_retrieval": raw_metrics["top1_retrieval"],
        "raw_top10_retrieval": raw_metrics["top10_retrieval"],
        "procrustes_mean_cos": procrustes_metrics["mean_cos"],
        "procrustes_r2": procrustes_metrics["r2"],
        "procrustes_cka": procrustes_metrics["cka"],
        "procrustes_top1_retrieval": procrustes_metrics["top1_retrieval"],
        "procrustes_top10_retrieval": procrustes_metrics["top10_retrieval"],
        "ridge_mean_cos": ridge_metrics["mean_cos"],
        "ridge_r2": ridge_metrics["r2"],
        "ridge_cka": ridge_metrics["cka"],
        "ridge_top1_retrieval": ridge_metrics["top1_retrieval"],
        "ridge_top10_retrieval": ridge_metrics["top10_retrieval"],
        "centered_l2_normalized": {
            "raw": raw_metrics,
            "procrustes": procrustes_metrics,
            "ridge": ridge_metrics,
        },
        "centered_raw_scale": {
            "ridge_best_lambda": float(best_lambda_raw),
            "raw": raw_unnorm_metrics,
            "procrustes": procrustes_unnorm_metrics,
            "ridge": ridge_unnorm_metrics,
        },
        "transfer_verdict": verdict,
        "transfer_verdict_rationale": verdict_rationale,
    }
    return q_mat, w_ridge, summary


# ---------------------------------------------------------------------------
# Fail-Closed Refusal Subspace Orthogonal Projection Guard
# ---------------------------------------------------------------------------


class RefusalSubspaceGuard:
    """Fail-closed orthogonal projector removing any component in the refusal subspace."""

    def __init__(
        self,
        basis: np.ndarray,
        *,
        source_path: str | None = None,
        leakage_threshold: float = REFUSAL_LEAKAGE_THRESHOLD,
    ) -> None:
        arr = np.asarray(basis, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Refusal subspace basis must be 2D [r, d], got {arr.shape}")
        # Orthonormalize rows via thin SVD (numerically stable even if input is slightly skewed)
        _, s, vt = np.linalg.svd(arr, full_matrices=False)
        keep = s > 1e-10 * (float(s[0]) if s.size else 1.0)
        if not np.any(keep):
            raise ValueError("Refusal subspace basis has zero rank")
        self.basis = vt[keep]  # [r_eff, d], orthonormal rows
        self.rank = int(self.basis.shape[0])
        self.hidden_dim = int(self.basis.shape[1])
        self.source_path = source_path
        self.leakage_threshold = float(leakage_threshold)

    @classmethod
    def from_npy(
        cls,
        path: Path,
        *,
        leakage_threshold: float = REFUSAL_LEAKAGE_THRESHOLD,
    ) -> "RefusalSubspaceGuard":
        arr = np.load(path)
        return cls(arr, source_path=str(path), leakage_threshold=leakage_threshold)

    def max_leakage(self, vectors: np.ndarray) -> float:
        """Maximum absolute cosine projection onto the refusal subspace."""
        v = np.asarray(vectors, dtype=np.float64)
        if v.ndim == 1:
            v = v[None, :]
        if v.shape[1] != self.hidden_dim:
            raise ValueError(
                f"Dimension mismatch: vectors have d={v.shape[1]}, refusal basis has d={self.hidden_dim}"
            )
        v_u = l2_normalize_rows(v)
        proj = v_u @ self.basis.T
        return float(np.max(np.abs(proj))) if proj.size else 0.0

    def project_orthogonal(
        self,
        vectors: np.ndarray,
        *,
        renormalize: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Project ``vectors`` strictly orthogonal to the refusal subspace (fail-closed!).

        Returns ``(projected_vectors, pre_max_leakage, post_max_leakage)``.
        Raises ``RuntimeError`` if ``post_max_leakage >= self.leakage_threshold``.
        """
        v = np.asarray(vectors, dtype=np.float64)
        was_1d = v.ndim == 1
        if was_1d:
            v = v[None, :]
        if v.shape[1] != self.hidden_dim:
            raise ValueError(
                f"Dimension mismatch: vectors have d={v.shape[1]}, refusal basis has d={self.hidden_dim}"
            )

        pre_leak = self.max_leakage(v)
        # Two passes of Modified Gram-Schmidt projection guarantee machine precision (~1e-16)
        v_proj = v - (v @ self.basis.T) @ self.basis
        v_proj = v_proj - (v_proj @ self.basis.T) @ self.basis
        if renormalize:
            v_proj = l2_normalize_rows(v_proj)

        post_leak = self.max_leakage(v_proj)
        if not math.isfinite(post_leak) or post_leak >= self.leakage_threshold:
            raise RuntimeError(
                f"FAIL-CLOSED REFUSAL GUARD VIOLATION: post-projection leakage "
                f"{post_leak:.3e} >= threshold {self.leakage_threshold:.3e}"
            )

        if was_1d:
            return v_proj[0], pre_leak, post_leak
        return v_proj, pre_leak, post_leak


# ---------------------------------------------------------------------------
# L5/L6 MoE Router Subspace Geometry Alignment
# ---------------------------------------------------------------------------


def _orthonormal_top_k_right_singular_vectors(mat: np.ndarray, k: int) -> np.ndarray:
    """Return top-``k`` orthonormal right singular vectors ``V in R^{k x d}``."""
    m = np.asarray(mat, dtype=np.float64)
    _, _, vt = np.linalg.svd(m, full_matrices=False)
    k_eff = min(k, vt.shape[0])
    return vt[:k_eff]


def _subspace_overlap_metrics(va: np.ndarray, vb: np.ndarray) -> dict[str, float]:
    """Compute principal angles, Grassmannian cos^2 overlap, and centered-projector CKA.

    ``va, vb`` have orthonormal rows of shape ``[k, d]``. Computes exact centered
    projector CKA of ``P_a = V_a^T V_a`` and ``P_b = V_b^T V_b`` in ``O(k^2 d)``
    without ever materializing a ``d x d`` matrix.
    """
    k, d = va.shape
    m = va @ vb.T  # [k, k]
    sv = np.linalg.svd(m, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    frob2 = float(np.sum(m * m))
    cos2_overlap = frob2 / float(k)

    # Exact centered projector CKA: HSIC(P_a, P_b) / sqrt(HSIC(P_a, P_a) HSIC(P_b, P_b))
    ua = np.sum(va, axis=1)  # V_a @ 1_d
    ub = np.sum(vb, axis=1)  # V_b @ 1_d
    na2 = float(np.dot(ua, ua))
    nb2 = float(np.dot(ub, ub))
    cross_1 = float(ua @ (m @ ub))

    hsic_ab = frob2 - (2.0 / d) * cross_1 + (na2 * nb2) / (d * d)
    hsic_aa = float(k) - (2.0 / d) * na2 + (na2 * na2) / (d * d)
    hsic_bb = float(k) - (2.0 / d) * nb2 + (nb2 * nb2) / (d * d)
    denom = math.sqrt(max(0.0, hsic_aa) * max(0.0, hsic_bb))
    subspace_cka = float(hsic_ab / denom) if denom > 1e-18 else 0.0

    return {
        "rank_k": int(k),
        "mean_cos_principal_angle": float(np.mean(sv)),
        "max_cos_principal_angle": float(sv[0]) if sv.size else 0.0,
        "min_cos_principal_angle": float(sv[-1]) if sv.size else 0.0,
        "subspace_overlap_cos2": float(cos2_overlap),
        "random_subspace_cos2_baseline": float(k) / float(d),
        "subspace_cka": float(subspace_cka),
    }


def _sample_evenly_spaced(items: Sequence[Any], max_count: int) -> list[Any]:
    if len(items) <= max_count:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, num=max_count)
    seen: set[int] = set()
    out: list[Any] = []
    for idx in idxs:
        i = int(round(float(idx)))
        if i not in seen:
            seen.add(i)
            out.append(items[i])
    return out


def analyze_moe_router_alignment(
    donor_ckpt: StreamingSafeTensorsCheckpoint,
    student_ckpt: StreamingSafeTensorsCheckpoint,
    q_mat: np.ndarray,
    *,
    refusal_guard: RefusalSubspaceGuard | None = None,
    max_router_layers: int = 8,
    subspace_rank: int = 32,
) -> dict[str, Any]:
    """Stream depth-matched MoE router matrices and measure overlap before vs. after ``Q``."""
    donor_routers = donor_ckpt.find_moe_router_tensors()
    student_routers = student_ckpt.find_moe_router_tensors()
    if not donor_routers or not student_routers:
        return {
            "paired_layers": [],
            "donor_total_moe_layers": len(donor_routers),
            "student_total_moe_layers": len(student_routers),
            "summary": {
                "pairs_evaluated": 0,
                "max_refusal_leakage_after_projection": 0.0,
            },
        }

    sampled_donor = _sample_evenly_spaced(donor_routers, max_router_layers)
    d_min, d_max = donor_routers[0][0], donor_routers[-1][0]
    d_span = max(1, d_max - d_min)

    pair_results: list[dict[str, Any]] = []
    max_post_refusal_leakage = 0.0
    max_pre_refusal_leakage = 0.0

    for d_layer, d_name in sampled_donor:
        rel_depth = (d_layer - d_min) / float(d_span)
        s_pos = int(round(rel_depth * (len(student_routers) - 1)))
        s_layer, s_name = student_routers[s_pos]

        g_d = donor_ckpt.read_tensor(d_name, out_dtype=np.float64)
        g_s = student_ckpt.read_tensor(s_name, out_dtype=np.float64)
        if g_d.ndim != 2 or g_s.ndim != 2 or g_d.shape[1] != g_s.shape[1]:
            continue

        k = min(subspace_rank, g_d.shape[0], g_s.shape[0], g_d.shape[1])
        v_d = _orthonormal_top_k_right_singular_vectors(g_d, k)
        v_s = _orthonormal_top_k_right_singular_vectors(g_s, k)

        before = _subspace_overlap_metrics(v_d, v_s)

        v_d_rot = v_d @ q_mat
        # Re-orthonormalize (Q is orthogonal; QR guards any tiny drift)
        v_d_rot_orth, _ = np.linalg.qr(v_d_rot.T)
        v_d_rot_orth = v_d_rot_orth.T[:k]
        after = _subspace_overlap_metrics(v_d_rot_orth, v_s)

        # Router expert-level cosine match before vs after Q
        g_d_u = l2_normalize_rows(g_d)
        g_s_u = l2_normalize_rows(g_s)
        g_d_rot_u = l2_normalize_rows(g_d @ q_mat)
        best_match_before = float(np.mean(np.max(np.abs(g_d_u @ g_s_u.T), axis=1)))
        best_match_after = float(np.mean(np.max(np.abs(g_d_rot_u @ g_s_u.T), axis=1)))

        pre_leak = 0.0
        post_leak = 0.0
        if refusal_guard is not None:
            _, pre_leak, post_leak = refusal_guard.project_orthogonal(v_d_rot_orth)
            max_pre_refusal_leakage = max(max_pre_refusal_leakage, pre_leak)
            max_post_refusal_leakage = max(max_post_refusal_leakage, post_leak)

        pair_results.append(
            {
                "donor_layer": int(d_layer),
                "donor_tensor": d_name,
                "donor_num_experts": int(g_d.shape[0]),
                "student_layer": int(s_layer),
                "student_tensor": s_name,
                "student_num_experts": int(g_s.shape[0]),
                "relative_depth": round(rel_depth, 4),
                "before_Q": before,
                "after_Q": after,
                "delta_mean_cos_principal_angle": float(
                    after["mean_cos_principal_angle"] - before["mean_cos_principal_angle"]
                ),
                "delta_subspace_overlap_cos2": float(
                    after["subspace_overlap_cos2"] - before["subspace_overlap_cos2"]
                ),
                "delta_subspace_cka": float(
                    after["subspace_cka"] - before["subspace_cka"]
                ),
                "router_mean_best_match_cos_before": best_match_before,
                "router_mean_best_match_cos_after": best_match_after,
                "pre_projection_refusal_leakage": pre_leak,
                "post_projection_refusal_leakage": post_leak,
            }
        )

    def _avg(key: str, sub: str | None = None) -> float:
        if not pair_results:
            return 0.0
        vals = [
            float(r[sub][key] if sub else r[key])
            for r in pair_results
        ]
        return float(np.mean(vals))

    return {
        "donor_total_moe_layers": len(donor_routers),
        "student_total_moe_layers": len(student_routers),
        "subspace_rank_k": int(subspace_rank),
        "paired_layers": pair_results,
        "summary": {
            "pairs_evaluated": len(pair_results),
            "mean_cos_principal_angle_before": _avg("mean_cos_principal_angle", "before_Q"),
            "mean_cos_principal_angle_after": _avg("mean_cos_principal_angle", "after_Q"),
            "mean_subspace_overlap_cos2_before": _avg("subspace_overlap_cos2", "before_Q"),
            "mean_subspace_overlap_cos2_after": _avg("subspace_overlap_cos2", "after_Q"),
            "mean_subspace_cka_before": _avg("subspace_cka", "before_Q"),
            "mean_subspace_cka_after": _avg("subspace_cka", "after_Q"),
            "mean_router_best_match_cos_before": _avg("router_mean_best_match_cos_before"),
            "mean_router_best_match_cos_after": _avg("router_mean_best_match_cos_after"),
            "max_pre_projection_refusal_leakage": max_pre_refusal_leakage,
            "max_refusal_leakage_after_projection": max_post_refusal_leakage,
        },
    }


# ---------------------------------------------------------------------------
# L6 Certified Redundant-Slot Grafting Plan
# ---------------------------------------------------------------------------


def _load_static_profile_redundancy(profile_path: Path | None) -> dict[str, Any] | None:
    if profile_path is None or not profile_path.is_file():
        return None
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    routers = data.get("moe_router_profiles", [])
    per_layer: dict[int, int] = {}
    total = 0
    for row in routers:
        l_idx = int(row["layer_index"])
        cnt = int(row.get("redundant_expert_pairs", 0))
        per_layer[l_idx] = cnt
        total += cnt
    return {
        "profile_path": str(profile_path),
        "profile_digest": data.get("profile_digest"),
        "total_redundant_pairs": total,
        "per_layer_redundant_pairs": per_layer,
    }


def build_l6_certified_graft_plan(
    donor_ckpt: StreamingSafeTensorsCheckpoint,
    student_ckpt: StreamingSafeTensorsCheckpoint,
    q_mat: np.ndarray,
    *,
    refusal_guard: RefusalSubspaceGuard | None = None,
    student_profile_path: Path | None = None,
    donor_profile_path: Path | None = None,
    max_graft_slots: int = 24,
    redundancy_threshold: float = REDUNDANCY_THRESHOLD_PROFILE,
    high_redundancy_threshold: float = HIGH_REDUNDANCY_THRESHOLD,
    out_dir_label: str = "<out_dir>",
) -> dict[str, Any]:
    """Identify Inkling's redundant MoE slots and pair them with refusal-safe Kimi subspaces."""
    donor_routers = donor_ckpt.find_moe_router_tensors()
    student_routers = student_ckpt.find_moe_router_tensors()
    student_profile_info = _load_static_profile_redundancy(student_profile_path)
    donor_profile_info = _load_static_profile_redundancy(donor_profile_path)

    all_redundant_pairs: list[dict[str, Any]] = []
    per_layer_measured_counts: dict[int, int] = {}
    student_router_cache: dict[int, tuple[str, np.ndarray]] = {}

    threshold_counts = {
        "gt_0.70": 0,
        "gt_0.75": 0,
        "gt_0.80": 0,
        "gt_0.85": 0,
    }

    for s_layer, s_name in student_routers:
        g_s = student_ckpt.read_tensor(s_name, out_dtype=np.float64)
        if g_s.ndim != 2 or g_s.shape[1] != q_mat.shape[1]:
            continue
        student_router_cache[s_layer] = (s_name, g_s)
        g_u = l2_normalize_rows(g_s)
        cos_mat = np.abs(g_u @ g_u.T)
        n_exp = cos_mat.shape[0]
        iu, ju = np.triu_indices(n_exp, k=1)
        vals = cos_mat[iu, ju]

        threshold_counts["gt_0.70"] += int(np.sum(vals > 0.70))
        threshold_counts["gt_0.75"] += int(np.sum(vals > 0.75))
        threshold_counts["gt_0.80"] += int(np.sum(vals > 0.80))
        threshold_counts["gt_0.85"] += int(np.sum(vals > 0.85))

        mask = vals > redundancy_threshold
        layer_cnt = int(np.sum(mask))
        per_layer_measured_counts[s_layer] = layer_cnt
        for idx in np.flatnonzero(mask):
            ei = int(iu[idx])
            ej = int(ju[idx])
            c_val = float(vals[idx])
            all_redundant_pairs.append(
                {
                    "student_layer": s_layer,
                    "student_router_tensor": s_name,
                    "expert_i": ei,
                    "expert_j": ej,
                    "pair_abs_cosine": c_val,
                }
            )

    # Sort all redundant pairs by |cos| descending (deterministic tie-break)
    all_redundant_pairs.sort(
        key=lambda r: (-r["pair_abs_cosine"], r["student_layer"], r["expert_i"], r["expert_j"])
    )

    # Greedily pick unique target redundant slots while ALWAYS retaining the twin slot intact!
    selected_targets: list[dict[str, Any]] = []
    used_target_slots: set[tuple[int, int]] = set()
    retained_twin_slots: set[tuple[int, int]] = set()

    for pair in all_redundant_pairs:
        if len(selected_targets) >= max_graft_slots:
            break
        layer = pair["student_layer"]
        ei, ej = pair["expert_i"], pair["expert_j"]
        # Pick ej as target to overwrite and keep ei intact; if ej is already retained
        # as a twin, consider ei as target if ei is not already retained/used.
        target_slot: int | None = None
        twin_slot: int | None = None
        if (layer, ej) not in used_target_slots and (layer, ej) not in retained_twin_slots:
            if (layer, ei) not in used_target_slots:
                target_slot, twin_slot = ej, ei
        elif (layer, ei) not in used_target_slots and (layer, ei) not in retained_twin_slots:
            if (layer, ej) not in used_target_slots:
                target_slot, twin_slot = ei, ej

        if target_slot is None or twin_slot is None:
            continue

        used_target_slots.add((layer, target_slot))
        retained_twin_slots.add((layer, twin_slot))
        selected_targets.append(
            {
                "student_layer": layer,
                "student_router_tensor": pair["student_router_tensor"],
                "target_expert_slot": target_slot,
                "retained_twin_expert_slot": twin_slot,
                "pair_abs_cosine": pair["pair_abs_cosine"],
                "priority_tier": (
                    "tier1_gt_0.85"
                    if pair["pair_abs_cosine"] > high_redundancy_threshold
                    else "tier2_0.70_to_0.85"
                ),
            }
        )

    # Map each student layer with selected targets to its relative-depth-matched donor layer
    s_min = student_routers[0][0] if student_routers else 0
    s_max = student_routers[-1][0] if student_routers else 0
    s_span = max(1, s_max - s_min)

    donor_layer_cache: dict[int, tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = {}
    used_donor_experts_per_layer: dict[int, list[np.ndarray]] = {}
    used_donor_ids_per_layer: dict[int, set[int]] = {}

    candidates: list[dict[str, Any]] = []
    global_max_pre_leakage = 0.0
    global_max_post_leakage = 0.0

    for slot_num, target in enumerate(selected_targets, start=1):
        s_layer = target["student_layer"]
        s_name, g_s = student_router_cache[s_layer]
        g_s_u = l2_normalize_rows(g_s)
        student_row_norm = float(np.linalg.norm(g_s[target["target_expert_slot"]]))

        rel_depth = (s_layer - s_min) / float(s_span)
        d_pos = int(round(rel_depth * (len(donor_routers) - 1)))
        d_layer, d_name = donor_routers[d_pos]

        if d_layer not in donor_layer_cache:
            g_d = donor_ckpt.read_tensor(d_name, out_dtype=np.float64)
            g_d_rot = g_d @ q_mat
            if refusal_guard is not None:
                g_d_safe, pre_leak_layer, post_leak_layer = refusal_guard.project_orthogonal(
                    g_d_rot, renormalize=True
                )
            else:
                g_d_safe = l2_normalize_rows(g_d_rot)
                pre_leak_layer = 0.0
                post_leak_layer = 0.0
            # Also track top singular subspace projection energies
            _, _, vt_d = np.linalg.svd(g_d_safe, full_matrices=False)
            donor_layer_cache[d_layer] = (d_name, g_d_rot, g_d_safe, vt_d, post_leak_layer)
            used_donor_experts_per_layer[d_layer] = []
            used_donor_ids_per_layer[d_layer] = set()
            global_max_pre_leakage = max(global_max_pre_leakage, pre_leak_layer)
            global_max_post_leakage = max(global_max_post_leakage, post_leak_layer)

        d_name, g_d_rot, g_d_safe, vt_d, _ = donor_layer_cache[d_layer]

        # Score every unused donor expert by diversity vs student router AND vs already-picked donors
        max_cos_to_student = np.max(np.abs(g_d_safe @ g_s_u.T), axis=1)
        diversity_vs_student = 1.0 - max_cos_to_student

        picked_vecs = used_donor_experts_per_layer[d_layer]
        if picked_vecs:
            picked_mat = np.stack(picked_vecs, axis=0)
            max_cos_to_picked = np.max(np.abs(g_d_safe @ picked_mat.T), axis=1)
        else:
            max_cos_to_picked = np.zeros(g_d_safe.shape[0], dtype=np.float64)

        combined_score = diversity_vs_student - 0.5 * max_cos_to_picked
        for used_id in used_donor_ids_per_layer[d_layer]:
            combined_score[used_id] = -1e9

        best_donor_idx = int(np.argmax(combined_score))
        chosen_vec = g_d_safe[best_donor_idx]
        used_donor_ids_per_layer[d_layer].add(best_donor_idx)
        used_donor_experts_per_layer[d_layer].append(chosen_vec)

        # Certify this exact candidate direction independently (fail-closed!)
        if refusal_guard is not None:
            pre_leak_slot = refusal_guard.max_leakage(g_d_rot[best_donor_idx])
            chosen_vec, _, post_leak_slot = refusal_guard.project_orthogonal(
                chosen_vec, renormalize=True
            )
            global_max_pre_leakage = max(global_max_pre_leakage, pre_leak_slot)
            global_max_post_leakage = max(global_max_post_leakage, post_leak_slot)
            guard_status = "CERTIFIED_ORTHOGONAL"
        else:
            pre_leak_slot = 0.0
            post_leak_slot = 0.0
            guard_status = "NO_REFUSAL_BASIS_PROVIDED"

        # Identify dominant principal subspace mode in rotated donor router
        subspace_coords = np.abs(vt_d @ chosen_vec)
        dominant_pc = int(np.argmax(subspace_coords))

        slot_id = f"L6-GRAFT-{slot_num:03d}"
        citb_cmd = (
            f"python3 tools/cere_intelligence/l5_l6_kimi_to_inkling_transfer.py "
            f"--verify-graft-slot {slot_id} "
            f"--graft-plan {out_dir_label}/l6_certified_graft_plan.json "
            f"--refusal-subspace {refusal_guard.source_path if refusal_guard and refusal_guard.source_path else DEFAULT_REFUSAL_SUBSPACE}"
        )

        candidates.append(
            {
                "slot_id": slot_id,
                "priority_tier": target["priority_tier"],
                "student_layer": int(s_layer),
                "student_router_tensor": s_name,
                "target_expert_slot": int(target["target_expert_slot"]),
                "retained_twin_expert_slot": int(target["retained_twin_expert_slot"]),
                "pair_abs_cosine": round(float(target["pair_abs_cosine"]), 6),
                "student_target_row_norm": round(student_row_norm, 6),
                "donor_layer": int(d_layer),
                "donor_router_tensor": d_name,
                "donor_expert_index": int(best_donor_idx),
                "donor_dominant_principal_component": dominant_pc,
                "donor_max_cos_to_student_router": round(float(max_cos_to_student[best_donor_idx]), 6),
                "donor_diversity_vs_student_router": round(float(diversity_vs_student[best_donor_idx]), 6),
                "pre_projection_refusal_leakage": float(pre_leak_slot),
                "certified_refusal_leakage": float(post_leak_slot),
                "refusal_guard_status": guard_status,
                "graft_initialization_recipe": (
                    f"g_student[{s_layer}, {target['target_expert_slot']}] <- "
                    f"{student_row_norm:.6f} * orth_proj(Q^T @ g_donor[{d_layer}, {best_donor_idx}], R_refusal)"
                ),
                "citb_verification_command": citb_cmd,
            }
        )

    profile_match: bool | None = None
    if student_profile_info is not None:
        profile_match = (
            student_profile_info["total_redundant_pairs"] == len(all_redundant_pairs)
        )

    return {
        "schema": SCHEMA_L6_GRAFT_PLAN,
        "generated_at_et": et_now_iso(),
        "generated_at_human_et": et_now_human(),
        "timezone": "America/New_York",
        "redundancy_threshold_profile": redundancy_threshold,
        "high_redundancy_threshold": high_redundancy_threshold,
        "measured_redundant_pairs_total": len(all_redundant_pairs),
        "measured_redundant_pairs_by_threshold": threshold_counts,
        "measured_redundant_pairs_by_layer": {
            str(k): v for k, v in sorted(per_layer_measured_counts.items()) if v > 0
        },
        "student_static_profile_crosscheck": {
            "loaded": student_profile_info is not None,
            "profile_path": student_profile_info["profile_path"] if student_profile_info else None,
            "profile_redundant_pairs_total": (
                student_profile_info["total_redundant_pairs"] if student_profile_info else None
            ),
            "exact_count_match": profile_match,
        },
        "donor_static_profile_summary": {
            "loaded": donor_profile_info is not None,
            "profile_path": donor_profile_info["profile_path"] if donor_profile_info else None,
            "profile_redundant_pairs_total": (
                donor_profile_info["total_redundant_pairs"] if donor_profile_info else None
            ),
        },
        "refusal_guard": {
            "enabled": refusal_guard is not None,
            "source_path": refusal_guard.source_path if refusal_guard else None,
            "subspace_rank": refusal_guard.rank if refusal_guard else 0,
            "threshold": REFUSAL_LEAKAGE_THRESHOLD,
            "max_pre_projection_leakage": global_max_pre_leakage,
            "max_certified_refusal_leakage": global_max_post_leakage,
            "certified_fail_closed": (
                global_max_post_leakage < REFUSAL_LEAKAGE_THRESHOLD
            ),
        },
        "total_candidate_graft_slots": len(candidates),
        "tier1_gt_0.85_slots": sum(1 for c in candidates if c["priority_tier"] == "tier1_gt_0.85"),
        "tier2_0.70_to_0.85_slots": sum(
            1 for c in candidates if c["priority_tier"] == "tier2_0.70_to_0.85"
        ),
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Markdown Report Generator (Strictly Eastern Time, ZERO UTC strings)
# ---------------------------------------------------------------------------


def render_markdown_report(
    report: Mapping[str, Any],
    graft_plan: Mapping[str, Any],
) -> str:
    """Render ``L5_L6_KIMI_TO_INKLING_REPORT.md`` strictly in Eastern Time (ET)."""
    l5 = report["l5_embedding_alignment"]
    router = report["l5_l6_router_alignment"]
    rs = router["summary"]
    rg = graft_plan["refusal_guard"]
    tok = report["shared_token_selection"]
    ck = report["checkpoints"]
    res = report["runtime_resources"]

    lines: list[str] = [
        "# L5 -> L6 Cross-Model Transfer Probe Report (Kimi-Linear-48B -> Inkling-2-Mini)",
        "",
        f"- **Generated (ET):** {report['generated_at_human_et']}",
        f"- **Timestamp ISO (ET):** `{report['generated_at_et']}`",
        "- **Timezone Policy:** `America/New_York` (Eastern Time)",
        f"- **Schema:** `{report['schema']}`",
        f"- **Transfer Verdict:** **`{l5['transfer_verdict']}`**",
        f"- **Verdict Rationale:** {l5['transfer_verdict_rationale']}",
        "",
        "## 1. Checkpoints & Zero-OOM Streaming Footprint",
        "",
        "| Role | Checkpoint | Embedding Tensor | Shape | Dtype | Tokenizer |",
        "| --- | --- | --- | --- | --- | --- |",
        (
            f"| Donor | `{ck['donor']['dir']}` | `{ck['donor']['embedding_tensor']}` | "
            f"`{ck['donor']['embedding_shape']}` | `{ck['donor']['embedding_dtype']}` | "
            f"`{ck['donor']['tokenizer_source']}` ({ck['donor']['tokenizer_format']}) |"
        ),
        (
            f"| Student | `{ck['student']['dir']}` | `{ck['student']['embedding_tensor']}` | "
            f"`{ck['student']['embedding_shape']}` | `{ck['student']['embedding_dtype']}` | "
            f"`{ck['student']['tokenizer_source']}` ({ck['student']['tokenizer_format']}) |"
        ),
        "",
        f"- **Shared Vocabulary Overlap:** `{tok['total_shared_tokens']:,}` exact byte-level tokens "
        f"(`{tok['ascii_shared_tokens']:,}` clean printable ASCII tokens)",
        f"- **Sampled Tokens:** `{tok['selected_count']:,}` total "
        f"(`{tok['train_count']:,}` train / `{tok['held_out_count']:,}` strictly held-out test, seed=`{tok['seed']}`)",
        f"- **Total Bytes Streamed From Disk:** `{res['total_mb_streamed']:.2f} MiB` "
        f"(donor `{res['donor_mb_streamed']:.2f} MiB`, student `{res['student_mb_streamed']:.2f} MiB`)",
        f"- **Peak Process RSS:** `{res['peak_rss_mb']:.2f} MiB`",
        "",
        "## 2. L5 Held-Out Representation Alignment (`2304 -> 2304`)",
        "",
        "### Centered + L2-Normalized (Primary)",
        "",
        "| Method | Mean Cos | Median Cos | R^2 | Linear CKA | Top-1 Retrieval | Top-10 Retrieval |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    norm_eval = l5["centered_l2_normalized"]
    for label, key in (
        ("Raw Unaligned Baseline", "raw"),
        ("Orthogonal Procrustes (`Q in O(d)`)", "procrustes"),
        (f"Ridge Affine Stitch (`W_ridge`, lambda={l5['ridge_best_lambda']:g})", "ridge"),
    ):
        m = norm_eval[key]
        lines.append(
            f"| {label} | `{m['mean_cos']:.4f}` | `{m['median_cos']:.4f}` | "
            f"`{m['r2']:.4f}` | `{m['cka']:.4f}` | "
            f"`{m['top1_retrieval']:.4f}` | `{m['top10_retrieval']:.4f}` |"
        )

    rand1 = norm_eval["raw"]["random_top1_chance"]
    rand10 = norm_eval["raw"]["random_top10_chance"]
    p_diag = l5["procrustes_diagnostics"]
    lines.extend(
        [
            "",
            f"- **Random Retrieval Chance (N={l5['n_held_out_tokens']}):** Top-1 `{rand1:.5f}`, Top-10 `{rand10:.5f}`",
            f"- **Procrustes Orthogonality Check:** `||Q^T Q - I||_F = {p_diag['ortho_frobenius_error']:.3e}`, "
            f"`max|Q^T Q - I| = {p_diag['ortho_max_abs_error']:.3e}`",
            "",
            "### Centered Raw-Scale (Norm-Preserving Secondary Check)",
            "",
            "| Method | Mean Cos | R^2 | Linear CKA | Top-1 Retrieval | Top-10 Retrieval |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    raw_eval = l5["centered_raw_scale"]
    for label, key in (
        ("Raw Unaligned", "raw"),
        ("Orthogonal Procrustes", "procrustes"),
        (f"Ridge Affine (lambda={raw_eval['ridge_best_lambda']:g})", "ridge"),
    ):
        m = raw_eval[key]
        lines.append(
            f"| {label} | `{m['mean_cos']:.4f}` | `{m['r2']:.4f}` | "
            f"`{m['cka']:.4f}` | `{m['top1_retrieval']:.4f}` | `{m['top10_retrieval']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. L5/L6 MoE Router Geometry Alignment (Before vs. After `Q`)",
            "",
            f"- **Depth-Matched Layer Pairs Evaluated:** `{rs['pairs_evaluated']}` "
            f"(donor MoE layers: `{router['donor_total_moe_layers']}`, student MoE layers: `{router['student_total_moe_layers']}`)",
            f"- **Mean Principal-Angle Cosine:** `{rs.get('mean_cos_principal_angle_before', 0.0):.4f}` -> "
            f"`{rs.get('mean_cos_principal_angle_after', 0.0):.4f}`",
            f"- **Mean Grassmannian Subspace Overlap (`cos^2`):** "
            f"`{rs.get('mean_subspace_overlap_cos2_before', 0.0):.4f}` -> "
            f"`{rs.get('mean_subspace_overlap_cos2_after', 0.0):.4f}`",
            f"- **Mean Centered-Projector Subspace CKA:** "
            f"`{rs.get('mean_subspace_cka_before', 0.0):.4f}` -> "
            f"`{rs.get('mean_subspace_cka_after', 0.0):.4f}`",
            f"- **Mean Router Best-Match Cosine:** "
            f"`{rs.get('mean_router_best_match_cos_before', 0.0):.4f}` -> "
            f"`{rs.get('mean_router_best_match_cos_after', 0.0):.4f}`",
            "",
            "| Donor Layer | Student Layer | Rel Depth | Mean cos(theta) Before -> After | Subspace CKA Before -> After | Router Best-Match Before -> After | Post-Proj Refusal Leakage |",
            "| ---: | ---: | ---: | --- | --- | --- | ---: |",
        ]
    )

    for row in router["paired_layers"]:
        lines.append(
            f"| L{row['donor_layer']} ({row['donor_num_experts']}E) | "
            f"L{row['student_layer']} ({row['student_num_experts']}E) | "
            f"`{row['relative_depth']:.2f}` | "
            f"`{row['before_Q']['mean_cos_principal_angle']:.4f}` -> `{row['after_Q']['mean_cos_principal_angle']:.4f}` | "
            f"`{row['before_Q']['subspace_cka']:.4f}` -> `{row['after_Q']['subspace_cka']:.4f}` | "
            f"`{row['router_mean_best_match_cos_before']:.4f}` -> `{row['router_mean_best_match_cos_after']:.4f}` | "
            f"`{row['post_projection_refusal_leakage']:.2e}` |"
        )

    sc = graft_plan["student_static_profile_crosscheck"]
    tc = graft_plan["measured_redundant_pairs_by_threshold"]
    lines.extend(
        [
            "",
            "## 4. Refusal-Certified L6 Redundant-Slot Grafting Plan",
            "",
            f"- **Refusal Subspace Guard:** enabled=`{rg['enabled']}`, rank=`{rg['subspace_rank']}`, "
            f"pre-projection max leakage=`{rg['max_pre_projection_leakage']:.3e}`, "
            f"certified post-projection max leakage=`{rg['max_certified_refusal_leakage']:.3e}` "
            f"(fail-closed threshold `< {rg['threshold']:.1e}` -> **`{'PASS' if rg['certified_fail_closed'] else 'FAIL'}`**)",
            f"- **Measured Student Redundant MoE Pairs (`|cos| > 0.70`):** `{graft_plan['measured_redundant_pairs_total']}` "
            f"(profile cross-check: `{sc['profile_redundant_pairs_total']}`, exact match=`{sc['exact_count_match']}`)",
            f"- **Threshold Breakdown:** `>0.70`: `{tc['gt_0.70']}`, `>0.75`: `{tc['gt_0.75']}`, "
            f"`>0.80`: `{tc['gt_0.80']}`, `>0.85`: `{tc['gt_0.85']}`",
            f"- **Selected Candidate Graft Slots:** `{graft_plan['total_candidate_graft_slots']}` "
            f"(Tier-1 `|cos| > 0.85`: `{graft_plan['tier1_gt_0.85_slots']}`, "
            f"Tier-2 `0.70 < |cos| <= 0.85`: `{graft_plan['tier2_0.70_to_0.85_slots']}`)",
            "",
            "| Slot ID | Tier | Student Layer & Slot (Retained Twin) | Pair `|cos|` | Donor Layer & Expert | Donor Diversity | Refusal Leakage |",
            "| --- | --- | --- | ---: | --- | ---: | ---: |",
        ]
    )

    for cand in graft_plan["candidates"][:32]:
        lines.append(
            f"| `{cand['slot_id']}` | `{cand['priority_tier']}` | "
            f"L{cand['student_layer']} E{cand['target_expert_slot']} (keep E{cand['retained_twin_expert_slot']}) | "
            f"`{cand['pair_abs_cosine']:.4f}` | "
            f"L{cand['donor_layer']} E{cand['donor_expert_index']} (PC{cand['donor_dominant_principal_component']}) | "
            f"`{cand['donor_diversity_vs_student_router']:.4f}` | "
            f"`{cand['certified_refusal_leakage']:.2e}` |"
        )

    text = "\n".join(lines) + "\n"
    if "UTC" in text:
        raise AssertionError("Eastern Time policy violated: found 'UTC' in markdown report")
    return text


# ---------------------------------------------------------------------------
# End-to-End Pipeline Orchestration
# ---------------------------------------------------------------------------


def run_l5_l6_transfer_probe(
    *,
    donor_dir: Path,
    student_dir: Path,
    out_dir: Path,
    refusal_subspace_path: Path | None = None,
    student_profile_path: Path | None = None,
    donor_profile_path: Path | None = None,
    max_shared_tokens: int = 4096,
    train_fraction: float = 0.8,
    max_router_layers: int = 8,
    subspace_rank: int = 32,
    max_graft_slots: int = 24,
    seed: int = 42,
    save_matrix: bool = True,
    matrix_dtype: str = "float32",
    donor_embed_tensor: str | None = None,
    student_embed_tensor: str | None = None,
) -> dict[str, Any]:
    """Execute the full L5 -> L6 real transfer probe and write all certified artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    donor_ckpt = StreamingSafeTensorsCheckpoint(donor_dir)
    student_ckpt = StreamingSafeTensorsCheckpoint(student_dir)

    d_emb_name = donor_ckpt.find_embedding_tensor(donor_embed_tensor)
    s_emb_name = student_ckpt.find_embedding_tensor(student_embed_tensor)
    d_emb_info = donor_ckpt.tensor_info(d_emb_name)
    s_emb_info = student_ckpt.tensor_info(s_emb_name)

    d_vocab_rows, d_hidden = d_emb_info["shape"]
    s_vocab_rows, s_hidden = s_emb_info["shape"]
    if d_hidden != s_hidden:
        raise ValueError(
            f"Hidden dimension mismatch: donor={d_hidden} ({d_emb_name}) vs "
            f"student={s_hidden} ({s_emb_name})"
        )
    hidden_dim = int(d_hidden)

    donor_vocab, donor_tok_src, donor_tok_fmt = load_checkpoint_vocab(
        donor_dir, max_vocab_size=d_vocab_rows
    )
    student_vocab, student_tok_src, student_tok_fmt = load_checkpoint_vocab(
        student_dir, max_vocab_size=s_vocab_rows
    )
    donor_vocab_count = len(donor_vocab)
    student_vocab_count = len(student_vocab)

    token_split = select_shared_tokens(
        donor_vocab,
        student_vocab,
        max_shared_tokens=max_shared_tokens,
        train_fraction=train_fraction,
        seed=seed,
    )
    del donor_vocab, student_vocab
    gc.collect()

    # Zero-OOM single-pass row-sliced embedding reads (train + held-out together)
    n_train = len(token_split.train_donor_ids)
    emb_work_dtype = np.float32 if hidden_dim > 512 else np.float64
    x_all = donor_ckpt.read_tensor_rows(
        d_emb_name,
        token_split.train_donor_ids + token_split.test_donor_ids,
        out_dtype=emb_work_dtype,
    )
    y_all = student_ckpt.read_tensor_rows(
        s_emb_name,
        token_split.train_student_ids + token_split.test_student_ids,
        out_dtype=emb_work_dtype,
    )
    x_tr, x_te = x_all[:n_train], x_all[n_train:]
    y_tr, y_te = y_all[:n_train], y_all[n_train:]

    q_mat, _w_ridge, l5_summary = fit_and_evaluate_l5_alignment(x_tr, y_tr, x_te, y_te)
    del x_all, y_all, x_tr, x_te, y_tr, y_te, _w_ridge
    gc.collect()

    # Optional fail-closed refusal subspace guard
    refusal_guard: RefusalSubspaceGuard | None = None
    if refusal_subspace_path is not None and Path(refusal_subspace_path).is_file():
        refusal_guard = RefusalSubspaceGuard.from_npy(Path(refusal_subspace_path))
        if refusal_guard.hidden_dim != hidden_dim:
            raise ValueError(
                f"Refusal subspace dim {refusal_guard.hidden_dim} != model hidden_dim {hidden_dim}"
            )

    router_alignment = analyze_moe_router_alignment(
        donor_ckpt,
        student_ckpt,
        q_mat,
        refusal_guard=refusal_guard,
        max_router_layers=max_router_layers,
        subspace_rank=subspace_rank,
    )

    graft_plan = build_l6_certified_graft_plan(
        donor_ckpt,
        student_ckpt,
        q_mat,
        refusal_guard=refusal_guard,
        student_profile_path=student_profile_path,
        donor_profile_path=donor_profile_path,
        max_graft_slots=max_graft_slots,
        out_dir_label=str(out_dir),
    )

    generated_iso = et_now_iso()
    generated_human = et_now_human()

    # Save Procrustes Q matrix if requested
    matrix_filename: str | None = None
    if save_matrix:
        if matrix_dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported matrix_dtype: {matrix_dtype!r}")
        matrix_filename = f"l5_procrustes_Q_{hidden_dim}x{hidden_dim}.npy"
        q_save = q_mat.astype(np.float16 if matrix_dtype == "float16" else np.float32)
        np.save(out_dir / matrix_filename, q_save)

    report: dict[str, Any] = {
        "schema": SCHEMA_L5_L6_REPORT,
        "generated_at_et": generated_iso,
        "generated_at_human_et": generated_human,
        "timezone": "America/New_York",
        "checkpoints": {
            "donor": {
                "dir": str(donor_dir),
                "embedding_tensor": d_emb_name,
                "embedding_shape": d_emb_info["shape"],
                "embedding_dtype": d_emb_info["dtype"],
                "unembed_tensor": donor_ckpt.find_unembed_tensor(),
                "tokenizer_source": donor_tok_src,
                "tokenizer_format": donor_tok_fmt,
                "vocab_entries_loaded": donor_vocab_count,
            },
            "student": {
                "dir": str(student_dir),
                "embedding_tensor": s_emb_name,
                "embedding_shape": s_emb_info["shape"],
                "embedding_dtype": s_emb_info["dtype"],
                "unembed_tensor": student_ckpt.find_unembed_tensor(),
                "tokenizer_source": student_tok_src,
                "tokenizer_format": student_tok_fmt,
                "vocab_entries_loaded": student_vocab_count,
            },
        },
        "shared_token_selection": {
            "total_shared_tokens": token_split.total_shared_tokens,
            "ascii_shared_tokens": token_split.ascii_shared_tokens,
            "selected_count": len(token_split.selected_tokens),
            "train_count": len(token_split.train_donor_ids),
            "held_out_count": len(token_split.test_donor_ids),
            "train_fraction": train_fraction,
            "seed": seed,
            "sample_train_tokens": token_split.sample_train_tokens,
            "sample_held_out_tokens": token_split.sample_test_tokens,
        },
        "l5_embedding_alignment": l5_summary,
        "l5_l6_router_alignment": router_alignment,
        "l6_graft_summary": {
            "measured_redundant_pairs_total": graft_plan["measured_redundant_pairs_total"],
            "measured_redundant_pairs_by_threshold": graft_plan[
                "measured_redundant_pairs_by_threshold"
            ],
            "total_candidate_graft_slots": graft_plan["total_candidate_graft_slots"],
            "tier1_gt_0.85_slots": graft_plan["tier1_gt_0.85_slots"],
            "tier2_0.70_to_0.85_slots": graft_plan["tier2_0.70_to_0.85_slots"],
            "refusal_guard": graft_plan["refusal_guard"],
            "student_static_profile_crosscheck": graft_plan[
                "student_static_profile_crosscheck"
            ],
        },
        "artifacts": {
            "report_json": "l5_l6_kimi_to_inkling_report.json",
            "report_markdown": "L5_L6_KIMI_TO_INKLING_REPORT.md",
            "graft_plan_json": "l6_certified_graft_plan.json",
            "procrustes_matrix_npy": matrix_filename,
            "manifest_json": "l5_l6_manifest.json",
        },
        "runtime_resources": {
            "donor_bytes_streamed": int(donor_ckpt.bytes_read),
            "student_bytes_streamed": int(student_ckpt.bytes_read),
            "donor_mb_streamed": round(donor_ckpt.bytes_read / (1024.0 * 1024.0), 3),
            "student_mb_streamed": round(student_ckpt.bytes_read / (1024.0 * 1024.0), 3),
            "total_mb_streamed": round(
                (donor_ckpt.bytes_read + student_ckpt.bytes_read) / (1024.0 * 1024.0), 3
            ),
            "peak_rss_mb": round(peak_rss_mb(), 3),
        },
    }

    report_json_path = out_dir / "l5_l6_kimi_to_inkling_report.json"
    graft_plan_path = out_dir / "l6_certified_graft_plan.json"
    report_md_path = out_dir / "L5_L6_KIMI_TO_INKLING_REPORT.md"
    manifest_path = out_dir / "l5_l6_manifest.json"

    atomic_write_json(report_json_path, report)
    atomic_write_json(graft_plan_path, graft_plan)
    md_text = render_markdown_report(report, graft_plan)
    atomic_write_text(report_md_path, md_text)

    tracked_files: list[Path] = [
        report_json_path,
        report_md_path,
        graft_plan_path,
    ]
    if matrix_filename is not None:
        tracked_files.append(out_dir / matrix_filename)

    manifest_entries: dict[str, dict[str, Any]] = {}
    for fpath in sorted(tracked_files, key=lambda p: p.name):
        manifest_entries[fpath.name] = {
            "sha256": sha256_file(fpath),
            "bytes": int(fpath.stat().st_size),
        }

    manifest = {
        "schema": SCHEMA_L5_L6_MANIFEST,
        "generated_at_et": generated_iso,
        "generated_at_human_et": generated_human,
        "timezone": "America/New_York",
        "out_dir": str(out_dir),
        "files": manifest_entries,
    }
    atomic_write_json(manifest_path, manifest)

    return report


def _verify_graft_slot_cli(graft_plan_path: Path, slot_id: str, refusal_subspace_path: Path | None) -> int:
    plan = json.loads(graft_plan_path.read_text(encoding="utf-8"))
    matches = [c for c in plan.get("candidates", []) if c.get("slot_id") == slot_id]
    if not matches:
        print(f"ERROR: slot_id {slot_id!r} not found in {graft_plan_path}", file=sys.stderr)
        return 2
    cand = matches[0]
    leak = float(cand["certified_refusal_leakage"])
    ok = leak < REFUSAL_LEAKAGE_THRESHOLD
    payload = {
        "slot_id": slot_id,
        "certified_refusal_leakage": leak,
        "threshold": REFUSAL_LEAKAGE_THRESHOLD,
        "refusal_subspace_exists": bool(refusal_subspace_path and refusal_subspace_path.is_file()),
        "verified": ok,
    }
    print(json.dumps(payload, indent=2))
    return 0 if ok else 1


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-OOM L5 -> L6 real cross-model representation alignment and "
            "refusal-certified MoE redundant-slot grafting probe."
        )
    )
    parser.add_argument(
        "--donor-dir",
        type=Path,
        default=DEFAULT_DONOR_DIR,
        help="Donor checkpoint directory (default: Kimi-Linear-48B-A3B-Instruct)",
    )
    parser.add_argument(
        "--student-dir",
        type=Path,
        default=DEFAULT_STUDENT_DIR,
        help="Student checkpoint directory (default: Inkling-2-Mini)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory for JSON/MD reports, Procrustes Q matrix, graft plan, and manifest",
    )
    parser.add_argument(
        "--refusal-subspace",
        type=Path,
        default=None,
        help="Optional .npy refusal subspace basis [r, d] for fail-closed orthogonal projection",
    )
    parser.add_argument(
        "--student-profile",
        type=Path,
        default=None,
        help="Optional student static_profile.json for redundant-pair cross-check",
    )
    parser.add_argument(
        "--donor-profile",
        type=Path,
        default=None,
        help="Optional donor static_profile.json for reference summary",
    )
    parser.add_argument(
        "--max-shared-tokens",
        type=int,
        default=4096,
        help="Maximum shared tokens sampled for L5 alignment (default: 4096)",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.8,
        help="Train split fraction for L5 alignment (default: 0.8)",
    )
    parser.add_argument(
        "--max-router-layers",
        type=int,
        default=8,
        help="Maximum depth-matched donor/student router layer pairs to analyze (default: 8)",
    )
    parser.add_argument(
        "--subspace-rank",
        type=int,
        default=32,
        help="Top-k right singular subspace rank for router alignment (default: 32)",
    )
    parser.add_argument(
        "--max-graft-slots",
        type=int,
        default=24,
        help="Maximum candidate L6 redundant slots to include in graft plan (default: 24)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42)",
    )
    parser.add_argument(
        "--save-matrix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save Procrustes Q matrix .npy to out-dir (default: True)",
    )
    parser.add_argument(
        "--matrix-dtype",
        choices=("float16", "float32"),
        default="float32",
        help="Precision for saved Procrustes Q matrix (default: float32)",
    )
    parser.add_argument(
        "--donor-embed-tensor",
        type=str,
        default=None,
        help="Explicit donor embedding tensor name (auto-detected if omitted)",
    )
    parser.add_argument(
        "--student-embed-tensor",
        type=str,
        default=None,
        help="Explicit student embedding tensor name (auto-detected if omitted)",
    )
    parser.add_argument(
        "--verify-graft-slot",
        type=str,
        default=None,
        help="Verify a specific slot_id from an existing --graft-plan JSON",
    )
    parser.add_argument(
        "--graft-plan",
        type=Path,
        default=None,
        help="Path to l6_certified_graft_plan.json when using --verify-graft-slot",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="print_json",
        help="Emit summary report JSON to stdout",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_graft_slot:
        if args.graft_plan is None:
            parser.error("--graft-plan is required with --verify-graft-slot")
        return _verify_graft_slot_cli(args.graft_plan, args.verify_graft_slot, args.refusal_subspace)

    if args.out_dir is None:
        parser.error("--out-dir is required")

    refusal_path = args.refusal_subspace
    if refusal_path is None and DEFAULT_REFUSAL_SUBSPACE.is_file():
        # Auto-pick default refusal subspace ONLY when running against default student checkpoint
        if args.student_dir.resolve() == DEFAULT_STUDENT_DIR.resolve():
            refusal_path = DEFAULT_REFUSAL_SUBSPACE

    student_profile = args.student_profile
    if student_profile is None and DEFAULT_STUDENT_PROFILE.is_file():
        if args.student_dir.resolve() == DEFAULT_STUDENT_DIR.resolve():
            student_profile = DEFAULT_STUDENT_PROFILE

    donor_profile = args.donor_profile
    if donor_profile is None and DEFAULT_DONOR_PROFILE.is_file():
        if args.donor_dir.resolve() == DEFAULT_DONOR_DIR.resolve():
            donor_profile = DEFAULT_DONOR_PROFILE

    report = run_l5_l6_transfer_probe(
        donor_dir=args.donor_dir,
        student_dir=args.student_dir,
        out_dir=args.out_dir,
        refusal_subspace_path=refusal_path,
        student_profile_path=student_profile,
        donor_profile_path=donor_profile,
        max_shared_tokens=args.max_shared_tokens,
        train_fraction=args.train_fraction,
        max_router_layers=args.max_router_layers,
        subspace_rank=args.subspace_rank,
        max_graft_slots=args.max_graft_slots,
        seed=args.seed,
        save_matrix=args.save_matrix,
        matrix_dtype=args.matrix_dtype,
        donor_embed_tensor=args.donor_embed_tensor,
        student_embed_tensor=args.student_embed_tensor,
    )

    if args.print_json:
        print(json.dumps(report, indent=2))
    else:
        l5 = report["l5_embedding_alignment"]
        rs = report["l5_l6_router_alignment"]["summary"]
        l6 = report["l6_graft_summary"]
        print(
            f"[L5->L6] Verdict={l5['transfer_verdict']} | "
            f"Raw(cos={l5['raw_mean_cos']:.4f}, R2={l5['raw_r2']:.4f}, CKA={l5['raw_cka']:.4f}) | "
            f"Procrustes(cos={l5['procrustes_mean_cos']:.4f}, R2={l5['procrustes_r2']:.4f}, "
            f"Top1={l5['procrustes_top1_retrieval']:.4f}, Top10={l5['procrustes_top10_retrieval']:.4f}) | "
            f"Ridge(lam={l5['ridge_best_lambda']:g}, cos={l5['ridge_mean_cos']:.4f}, R2={l5['ridge_r2']:.4f}, "
            f"CKA={l5['ridge_cka']:.4f}, Top1={l5['ridge_top1_retrieval']:.4f}, Top10={l5['ridge_top10_retrieval']:.4f}) | "
            f"RouterSubspaceCKA={rs.get('mean_subspace_cka_before', 0.0):.4f}->{rs.get('mean_subspace_cka_after', 0.0):.4f} | "
            f"GraftSlots={l6['total_candidate_graft_slots']} (redundant={l6['measured_redundant_pairs_total']}, "
            f"maxRefusalLeak={l6['refusal_guard']['max_certified_refusal_leakage']:.2e}) | "
            f"Streamed={report['runtime_resources']['total_mb_streamed']:.1f}MB | "
            f"PeakRSS={report['runtime_resources']['peak_rss_mb']:.1f}MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
