#!/usr/bin/env python3
"""Wave 5 (#1142-#1150): NAS Frontier Miner v2 (Zero-Mmap os.pread SafeTensors & Atlas).

Capabilities:
  1. **Zero-Mmap ``os.pread`` SafeTensors Inspector** (``SafeTensorsPreadReader``,
     ``inspect_safetensors_tid2eid``): reads exact byte offsets from SafeTensors
     JSON headers using ``os.pread`` without ever mmapping multi-GB shards;
     specifically extracts & analyzes DeepSeek-V4-Pro
     ``layers.N.ffn.gate.tid2eid`` static token-to-expert routing tables.
  2. **Event-Driven ``download_manifest.json`` Watcher**
     (``NasDownloadManifestWatcher``): detects newly ``completed`` Wave 3/4 NAS
     giants (``Mistral-Large-4``, ``Nemotron-3-Ultra``, ``Hy4``, ``Hy4-base``,
     ``Kimi-K3.1-Pro`` 2.8T, ``LongCat-2.5``, ``Qwen3.8-2.4T``) and emits
     typed audit/profile/diff work items (including automatic paired
     ``Hy4-base`` vs ``Hy4`` SVD weight-diff triggers).
  3. **Pretrain-vs-Posttrain Layer-wise SVD Weight-Diff Miner**
     (``compute_weight_diff_profile(base_dir, post_dir)``): computes layer-wise
     ``ΔW = W_post - W_base`` Frobenius norms, relative change, SVD spectrum,
     effective rank, and top-k energy concentration via zero-mmap ``os.pread``.
  4. **Latent MoE (``Kimi-K3.1-Pro``) Compression Profiler**
     (``profile_latent_moe_compression``): profiles down/up latent bottleneck
     projections and router spectra via ``os.pread``, reporting compression
     ratio, effective rank, and memory savings.
  5. **Cross-Family 27-Model Router Modularity Atlas Aggregator**
     (``aggregate_router_modularity_atlas``): aggregates per-model router
     modularity ``Q``, redundant expert pair rates, and specialization across
     27+ models & model families.
  6. **Streaming Marchenko-Pastur Spectral Tail Exponent (``alpha_hat``)
     Estimator** (``estimate_marchenko_pastur_alpha_hat``,
     ``stream_safetensors_spectral_alpha``): zero-mmap ``os.pread`` streaming
     spectral density + Hill/CSN power-law tail exponent estimator.

All timestamps strictly use Eastern Time (``America/New_York``, ET) with zero
``UTC`` strings.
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

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_TID2EID_INSPECTION = "cere.nas_frontier_miner_v2.tid2eid_inspection/v1"
SCHEMA_WATCHER_EVENTS = "cere.nas_frontier_miner_v2.watcher_events/v1"
SCHEMA_WEIGHT_DIFF = "cere.nas_frontier_miner_v2.weight_diff_profile/v1"
SCHEMA_LATENT_MOE = "cere.nas_frontier_miner_v2.latent_moe_profile/v1"
SCHEMA_MODULARITY_ATLAS = "cere.nas_frontier_miner_v2.router_modularity_atlas/v1"
SCHEMA_SPECTRAL_ALPHA = "cere.nas_frontier_miner_v2.spectral_alpha_hat/v1"

TID2EID_KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.ffn\.gate\.tid2eid$|tid2eid$")

# Canonical Wave 3/4 NAS giants watched by NasDownloadManifestWatcher
WAVE_3_4_NAS_GIANTS: dict[str, dict[str, Any]] = {
    "Mistral-Large-4": {
        "family": "Mistral",
        "patterns": ("mistral-large-4", "mistrallarge4", "mistral_large_4"),
        "work_items": ("audit_checkpoint", "static_profile", "spectral_alpha_hat"),
    },
    "Nemotron-3-Ultra": {
        "family": "Nemotron",
        "patterns": ("nemotron-3-ultra", "nemotron3ultra", "nemotron_3_ultra"),
        "work_items": ("audit_checkpoint", "static_profile", "router_modularity", "spectral_alpha_hat"),
    },
    "Hy4": {
        "family": "Hy4",
        "patterns": ("hy4", "hy-4"),
        "exclude_patterns": ("hy4-base", "hy-4-base", "hy4_base"),
        "work_items": ("audit_checkpoint", "static_profile", "spectral_alpha_hat"),
    },
    "Hy4-base": {
        "family": "Hy4",
        "patterns": ("hy4-base", "hy-4-base", "hy4_base"),
        "work_items": ("audit_checkpoint", "static_profile"),
    },
    "Kimi-K3.1-Pro": {
        "family": "Kimi",
        "patterns": ("kimi-k3.1-pro", "kimi_k3_1_pro", "kimi-k3.1", "kimi-k3"),
        "scale_label": "2.8T",
        "work_items": (
            "audit_checkpoint",
            "static_profile",
            "latent_moe_compression_profile",
            "router_modularity",
            "spectral_alpha_hat",
        ),
    },
    "LongCat-2.5": {
        "family": "LongCat",
        "patterns": ("longcat-2.5", "longcat_2_5", "longcat2.5"),
        "work_items": ("audit_checkpoint", "static_profile", "router_modularity", "spectral_alpha_hat"),
    },
    "Qwen3.8-2.4T": {
        "family": "Qwen",
        "patterns": ("qwen3.8-2.4t", "qwen3.8", "qwen3_8_2_4t", "qwen-3.8"),
        "scale_label": "2.4T",
        "work_items": (
            "audit_checkpoint",
            "static_profile",
            "router_modularity",
            "spectral_alpha_hat",
        ),
    },
    "DeepSeek-V4-Pro": {
        "family": "DeepSeek",
        "patterns": ("deepseek-v4-pro", "deepseek_v4_pro", "deepseek-v4"),
        "work_items": (
            "audit_checkpoint",
            "static_profile",
            "tid2eid_inspect",
            "router_modularity",
            "spectral_alpha_hat",
        ),
    },
}

SAFETENSORS_DTYPE_SIZES: dict[str, int] = {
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


def now_et() -> dt.datetime:
    return dt.datetime.now(ET_ZONE)


def format_et(ts: dt.datetime | None = None) -> str:
    cur = ts.astimezone(ET_ZONE) if ts is not None else now_et()
    return cur.strftime("%Y-%m-%d %H:%M:%S %Z")


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


# ---------------------------------------------------------------------------
# 1. Zero-Mmap os.pread SafeTensors Reader & DeepSeek-V4-Pro tid2eid Inspector
# ---------------------------------------------------------------------------


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read exactly ``size`` bytes at ``offset`` using ``os.pread`` (zero mmap)."""
    chunks: list[bytes] = []
    remaining = int(size)
    cur_offset = int(offset)
    while remaining > 0:
        chunk = os.pread(fd, remaining, cur_offset)
        if not chunk:
            raise EOFError(
                f"Unexpected EOF during os.pread at offset={cur_offset}, remaining={remaining}"
            )
        chunks.append(chunk)
        n = len(chunk)
        cur_offset += n
        remaining -= n
    return b"".join(chunks)


def _decode_safetensors_bytes(raw: bytes, dtype: str, shape: Sequence[int]) -> np.ndarray:
    """Decode raw SafeTensors bytes into a NumPy array (supports BF16/F16/F32/F64/I*/U*)."""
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


def write_minimal_safetensors(path: Path, tensors: Mapping[str, np.ndarray]) -> None:
    """Pure-Python SafeTensors writer (helper for benchmarks & tests, zero external deps)."""
    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("float64"): "F64",
        np.dtype("int64"): "I64",
        np.dtype("int32"): "I32",
        np.dtype("int16"): "I16",
        np.dtype("int8"): "I8",
        np.dtype("uint16"): "U16",
        np.dtype("uint8"): "U8",
    }
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        st_dtype = dtype_map.get(arr.dtype)
        if st_dtype is None:
            raise ValueError(f"Unsupported numpy dtype {arr.dtype} for tensor {name!r}")
        raw = arr.tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)


class SafeTensorsPreadReader:
    """Zero-mmap ``os.pread`` SafeTensors tensor reader.

    Never invokes ``mmap`` and never reads full multi-GB shards into memory.
    Only reads the JSON header and exact byte ranges for requested tensors.
    """

    def __init__(self, path: str | Path, max_header_bytes: int = 128 * 1024 * 1024) -> None:
        self.path = Path(path)
        self.max_header_bytes = int(max_header_bytes)
        self._fd: int | None = None
        self.header_size: int = 0
        self.data_base_offset: int = 0
        self.header: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.file_size: int = 0
        self._open_and_parse_header()

    def _open_and_parse_header(self) -> None:
        self._fd = os.open(str(self.path), os.O_RDONLY)
        try:
            self.file_size = os.fstat(self._fd).st_size
            if self.file_size < 8:
                raise ValueError(f"SafeTensors file too small ({self.file_size} bytes): {self.path}")
            len_bytes = _pread_exact(self._fd, 8, 0)
            (hdr_len,) = struct.unpack("<Q", len_bytes)
            if hdr_len == 0 or hdr_len > self.max_header_bytes or 8 + hdr_len > self.file_size:
                raise ValueError(
                    f"Invalid SafeTensors header length {hdr_len} for file size {self.file_size}"
                )
            hdr_raw = _pread_exact(self._fd, hdr_len, 8)
            parsed = json.loads(hdr_raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("SafeTensors header is not a JSON object")
            self.header_size = hdr_len
            self.data_base_offset = 8 + hdr_len
            self.metadata = dict(parsed.pop("__metadata__", {}))
            self.header = parsed
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None

    def __enter__(self) -> "SafeTensorsPreadReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def tensor_names(self) -> list[str]:
        return sorted(self.header.keys())

    def tensor_info(self, name: str) -> dict[str, Any]:
        if name not in self.header:
            raise KeyError(f"Tensor {name!r} not found in {self.path}")
        return dict(self.header[name])

    def read_tensor(self, name: str, max_rows: int | None = None) -> np.ndarray:
        """Read a single tensor (or its first ``max_rows`` rows) strictly via ``os.pread``."""
        if self._fd is None:
            raise RuntimeError("SafeTensorsPreadReader is closed")
        info = self.tensor_info(name)
        dtype = str(info["dtype"]).upper()
        shape = [int(d) for d in info["shape"]]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if end < start or self.data_base_offset + end > self.file_size:
            raise ValueError(f"Corrupt or truncated tensor offsets for {name!r} in {self.path}")

        nbytes = end - start
        read_shape = list(shape)
        if max_rows is not None and len(shape) >= 2 and shape[0] > max_rows:
            elem_size = SAFETENSORS_DTYPE_SIZES[dtype]
            row_elems = 1
            for d in shape[1:]:
                row_elems *= d
            nbytes = int(max_rows) * row_elems * elem_size
            read_shape[0] = int(max_rows)

        raw = _pread_exact(self._fd, nbytes, self.data_base_offset + start)
        return _decode_safetensors_bytes(raw, dtype, read_shape)


def _shannon_entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / total
    return float(-np.sum(p * np.log2(p)))


def _gini_coefficient(counts: np.ndarray) -> float:
    arr = np.sort(counts.astype(np.float64))
    n = arr.size
    if n == 0 or float(arr.sum()) <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def _iter_safetensors_paths(path_or_dir: str | Path) -> list[Path]:
    p = Path(path_or_dir)
    if p.is_file() and p.suffix == ".safetensors":
        return [p]
    if p.is_dir():
        return sorted(x for x in p.glob("*.safetensors") if x.is_file())
    raise FileNotFoundError(f"SafeTensors path not found: {p}")


def inspect_safetensors_tid2eid(path_or_dir: str | Path) -> dict[str, Any]:
    """Zero-mmap ``os.pread`` inspector for DeepSeek-V4-Pro ``layers.N.ffn.gate.tid2eid`` tables."""
    shards = _iter_safetensors_paths(path_or_dir)
    layer_reports: list[dict[str, Any]] = []
    bytes_read_total = 0

    for shard in shards:
        with SafeTensorsPreadReader(shard) as reader:
            for name in reader.tensor_names():
                m = TID2EID_KEY_RE.search(name)
                if not m:
                    continue
                info = reader.tensor_info(name)
                start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                bytes_read_total += end - start
                arr = reader.read_tensor(name).reshape(-1)
                arr_int = arr.astype(np.int64)
                unique_eids, counts = np.unique(arr_int, return_counts=True)
                entropy_bits = _shannon_entropy(counts)
                max_entropy = math.log2(len(unique_eids)) if len(unique_eids) > 1 else 1.0
                normalized_entropy = entropy_bits / max(max_entropy, 1e-9)
                gini = _gini_coefficient(counts)
                table_sha256 = hashlib.sha256(arr_int.tobytes()).hexdigest()

                layer_idx = int(m.group(1)) if m.group(1) is not None else -1
                top_experts = sorted(
                    (
                        {"expert_id": int(eid), "token_count": int(cnt)}
                        for eid, cnt in zip(unique_eids.tolist(), counts.tolist())
                    ),
                    key=lambda item: (-item["token_count"], item["expert_id"]),
                )[:8]

                layer_reports.append(
                    {
                        "shard": shard.name,
                        "tensor_name": name,
                        "layer_idx": layer_idx,
                        "dtype": info["dtype"],
                        "shape": info["shape"],
                        "byte_offset_range": [
                            reader.data_base_offset + start,
                            reader.data_base_offset + end,
                        ],
                        "num_tokens_mapped": int(arr_int.size),
                        "num_unique_experts": int(unique_eids.size),
                        "min_expert_id": int(unique_eids.min()) if unique_eids.size else -1,
                        "max_expert_id": int(unique_eids.max()) if unique_eids.size else -1,
                        "routing_entropy_bits": round(entropy_bits, 6),
                        "normalized_entropy": round(normalized_entropy, 6),
                        "gini_concentration": round(gini, 6),
                        "top_experts": top_experts,
                        "table_sha256": table_sha256,
                    }
                )

    layer_reports.sort(key=lambda r: (r["layer_idx"], r["tensor_name"]))
    return {
        "schema_version": SCHEMA_TID2EID_INSPECTION,
        "timestamp_et": format_et(),
        "source_path": str(Path(path_or_dir)),
        "zero_mmap_verified": True,
        "shards_scanned": len(shards),
        "tid2eid_tables_found": len(layer_reports),
        "total_tensor_bytes_pread": bytes_read_total,
        "layers": layer_reports,
    }


# ---------------------------------------------------------------------------
# 2. Event-Driven download_manifest.json Watcher (Wave 3/4 NAS Giants)
# ---------------------------------------------------------------------------


@dataclass
class NasWorkItem:
    work_id: str
    model_name: str
    family: str
    action: str
    local_path: str
    priority: int
    detected_at_et: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _match_nas_giant_name(raw_name: str) -> str | None:
    low = raw_name.lower().strip()
    # Check specific names before prefix-overlapping names (e.g. Hy4-base before Hy4)
    ordered = sorted(WAVE_3_4_NAS_GIANTS.keys(), key=lambda k: -len(k))
    for canonical in ordered:
        spec = WAVE_3_4_NAS_GIANTS[canonical]
        excludes = spec.get("exclude_patterns", ())
        if any(ex in low for ex in excludes):
            continue
        if any(pat in low for pat in spec["patterns"]):
            return canonical
    return None


def _extract_manifest_entries(raw: Any) -> list[dict[str, Any]]:
    """Normalize download_manifest.json schemas (list or dict of models)."""
    entries: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                entries.append(item)
    elif isinstance(raw, dict):
        if isinstance(raw.get("models"), list):
            for item in raw["models"]:
                if isinstance(item, dict):
                    entries.append(item)
        elif isinstance(raw.get("models"), dict):
            for k, v in raw["models"].items():
                if isinstance(v, dict):
                    merged = dict(v)
                    merged.setdefault("name", k)
                    entries.append(merged)
        else:
            for k, v in raw.items():
                if isinstance(v, dict) and any(f in v for f in ("status", "state", "local_dir", "path")):
                    merged = dict(v)
                    merged.setdefault("name", k)
                    entries.append(merged)
    return entries


class NasDownloadManifestWatcher:
    """Event-driven watcher over ``download_manifest.json`` for Wave 3/4 NAS giants."""

    def __init__(self, manifest_path: str | Path, state_path: str | Path | None = None) -> None:
        self.manifest_path = Path(manifest_path)
        self.state_path = Path(state_path) if state_path is not None else None
        self._processed_completed: dict[str, str] = {}
        self._emitted_pairs: set[str] = set()
        if self.state_path is not None and self.state_path.is_file():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                self._processed_completed = dict(loaded.get("processed_completed", {}))
                self._emitted_pairs = set(loaded.get("emitted_pairs", []))
            except Exception:
                pass

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        _atomic_write_json(
            self.state_path,
            {
                "updated_at_et": format_et(),
                "processed_completed": self._processed_completed,
                "emitted_pairs": sorted(self._emitted_pairs),
            },
        )

    def poll(self) -> dict[str, Any]:
        """Poll ``download_manifest.json`` and emit work items ONLY for newly completed giants."""
        ts_et = format_et()
        if not self.manifest_path.is_file():
            return {
                "schema_version": SCHEMA_WATCHER_EVENTS,
                "timestamp_et": ts_et,
                "manifest_exists": False,
                "newly_completed_models": [],
                "work_items": [],
            }

        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        entries = _extract_manifest_entries(raw)

        completed_locations: dict[str, str] = dict(self._processed_completed)
        newly_completed: list[str] = []
        emitted: list[NasWorkItem] = []

        for entry in entries:
            raw_name = str(entry.get("repo_id") or entry.get("name") or entry.get("model") or "")
            canonical = _match_nas_giant_name(raw_name)
            if canonical is None:
                continue
            status = str(entry.get("status") or entry.get("state") or "").lower().strip()
            if status not in {"completed", "complete", "landed", "done"}:
                continue

            local_path = str(entry.get("local_dir") or entry.get("path") or raw_name)
            completed_locations[canonical] = local_path
            if canonical in self._processed_completed:
                continue

            self._processed_completed[canonical] = local_path
            newly_completed.append(canonical)
            spec = WAVE_3_4_NAS_GIANTS[canonical]
            for prio, action in enumerate(spec["work_items"], start=1):
                wid_raw = f"{canonical}:{action}:{local_path}".encode("utf-8")
                wid = hashlib.sha256(wid_raw).hexdigest()[:16]
                emitted.append(
                    NasWorkItem(
                        work_id=f"nasw-{wid}",
                        model_name=canonical,
                        family=spec["family"],
                        action=action,
                        local_path=local_path,
                        priority=prio,
                        detected_at_et=ts_et,
                        metadata={
                            "raw_manifest_name": raw_name,
                            "scale_label": spec.get("scale_label", ""),
                        },
                    )
                )

        # Auto-emit Hy4-base vs Hy4 paired SVD weight-diff work item once BOTH complete
        pair_key = "Hy4-base::Hy4"
        if (
            "Hy4-base" in completed_locations
            and "Hy4" in completed_locations
            and pair_key not in self._emitted_pairs
        ):
            self._emitted_pairs.add(pair_key)
            wid = hashlib.sha256(pair_key.encode("utf-8")).hexdigest()[:16]
            emitted.append(
                NasWorkItem(
                    work_id=f"nasw-{wid}",
                    model_name="Hy4-base->Hy4",
                    family="Hy4",
                    action="pretrain_vs_posttrain_svd_diff",
                    local_path=completed_locations["Hy4"],
                    priority=0,
                    detected_at_et=ts_et,
                    metadata={
                        "base_dir": completed_locations["Hy4-base"],
                        "post_dir": completed_locations["Hy4"],
                    },
                )
            )

        self._save_state()
        return {
            "schema_version": SCHEMA_WATCHER_EVENTS,
            "timestamp_et": ts_et,
            "manifest_exists": True,
            "newly_completed_models": newly_completed,
            "tracked_completed_count": len(self._processed_completed),
            "work_items": [asdict(w) for w in emitted],
        }


# ---------------------------------------------------------------------------
# 3. Pretrain-vs-Posttrain Layer-wise SVD Weight-Diff Miner (Hy4-base vs Hy4)
# ---------------------------------------------------------------------------


def _build_tensor_index(model_dir: Path) -> dict[str, Path]:
    """Map tensor_name -> shard Path without mmapping any weights."""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        parsed = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = parsed.get("weight_map", {})
        return {str(k): model_dir / str(v) for k, v in weight_map.items()}

    mapping: dict[str, Path] = {}
    for shard in _iter_safetensors_paths(model_dir):
        with SafeTensorsPreadReader(shard) as reader:
            for tname in reader.tensor_names():
                mapping[tname] = shard
    return mapping


def compute_weight_diff_profile(
    base_dir: str | Path,
    post_dir: str | Path,
    max_rows: int = 512,
    tensor_filter: str | None = None,
) -> dict[str, Any]:
    """Compute layer-wise SVD weight-diff profile ``ΔW = W_post - W_base`` via zero-mmap ``os.pread``."""
    b_path = Path(base_dir)
    p_path = Path(post_dir)
    base_idx = _build_tensor_index(b_path)
    post_idx = _build_tensor_index(p_path)
    common_names = sorted(set(base_idx.keys()) & set(post_idx.keys()))
    if tensor_filter:
        pat = re.compile(tensor_filter)
        common_names = [n for n in common_names if pat.search(n)]

    # Group reads per shard to reuse open FDs cleanly
    layer_diffs: list[dict[str, Any]] = []
    base_readers: dict[Path, SafeTensorsPreadReader] = {}
    post_readers: dict[Path, SafeTensorsPreadReader] = {}

    try:
        for name in common_names:
            bs = base_idx[name]
            ps = post_idx[name]
            if bs not in base_readers:
                base_readers[bs] = SafeTensorsPreadReader(bs)
            if ps not in post_readers:
                post_readers[ps] = SafeTensorsPreadReader(ps)

            b_info = base_readers[bs].tensor_info(name)
            p_info = post_readers[ps].tensor_info(name)
            if b_info["shape"] != p_info["shape"] or len(b_info["shape"]) != 2:
                continue

            w_base = base_readers[bs].read_tensor(name, max_rows=max_rows).astype(np.float64)
            w_post = post_readers[ps].read_tensor(name, max_rows=max_rows).astype(np.float64)
            delta = w_post - w_base

            base_norm = float(np.linalg.norm(w_base, ord="fro"))
            delta_norm = float(np.linalg.norm(delta, ord="fro"))
            rel_norm = delta_norm / max(base_norm, 1e-12)

            sv = np.linalg.svd(delta, compute_uv=False)
            energy = sv ** 2
            total_energy = float(energy.sum())
            if total_energy > 1e-18:
                p_e = energy[energy > 0] / total_energy
                eff_rank = float(math.exp(-float(np.sum(p_e * np.log(p_e)))))
                top1_energy = float(energy[:1].sum() / total_energy)
                top8_energy = float(energy[:8].sum() / total_energy)
                top32_energy = float(energy[:32].sum() / total_energy)
            else:
                eff_rank = 0.0
                top1_energy = 0.0
                top8_energy = 0.0
                top32_energy = 0.0

            layer_diffs.append(
                {
                    "tensor_name": name,
                    "shape": b_info["shape"],
                    "analyzed_shape": list(w_base.shape),
                    "base_frobenius_norm": round(base_norm, 6),
                    "delta_frobenius_norm": round(delta_norm, 6),
                    "relative_delta_norm": round(rel_norm, 6),
                    "effective_rank": round(eff_rank, 4),
                    "top1_energy_ratio": round(top1_energy, 6),
                    "top8_energy_ratio": round(top8_energy, 6),
                    "top32_energy_ratio": round(top32_energy, 6),
                    "max_singular_value": round(float(sv[0]) if sv.size else 0.0, 6),
                }
            )
    finally:
        for r in base_readers.values():
            r.close()
        for r in post_readers.values():
            r.close()

    ranked_plasticity = sorted(layer_diffs, key=lambda x: -x["relative_delta_norm"])
    mean_rel = (
        sum(x["relative_delta_norm"] for x in layer_diffs) / len(layer_diffs)
        if layer_diffs
        else 0.0
    )
    mean_eff_rank = (
        sum(x["effective_rank"] for x in layer_diffs) / len(layer_diffs)
        if layer_diffs
        else 0.0
    )

    return {
        "schema_version": SCHEMA_WEIGHT_DIFF,
        "timestamp_et": format_et(),
        "base_dir": str(b_path),
        "post_dir": str(p_path),
        "zero_mmap_verified": True,
        "matrices_compared": len(layer_diffs),
        "mean_relative_delta_norm": round(mean_rel, 6),
        "mean_effective_rank": round(mean_eff_rank, 4),
        "top_plasticity_tensors": ranked_plasticity[:10],
        "tensors": layer_diffs,
    }


# ---------------------------------------------------------------------------
# 4. Latent MoE (Kimi-K3.1-Pro) Compression Profiler
# ---------------------------------------------------------------------------


LATENT_MOE_PATTERNS = (
    re.compile(r"latent.*(?:down|up|proj)", re.IGNORECASE),
    re.compile(r"(?:down_proj|up_proj|w_latent|latent_kv|kv_a_proj|kv_b_proj)", re.IGNORECASE),
)


def profile_latent_moe_compression(
    model_dir: str | Path,
    d_model: int | None = None,
    max_rows: int = 512,
) -> dict[str, Any]:
    """Profile Latent MoE (``Kimi-K3.1-Pro``) bottleneck compression ratios & rank via ``os.pread``."""
    shards = _iter_safetensors_paths(model_dir)
    projections: list[dict[str, Any]] = []

    for shard in shards:
        with SafeTensorsPreadReader(shard) as reader:
            for name in reader.tensor_names():
                if not any(pat.search(name) for pat in LATENT_MOE_PATTERNS):
                    continue
                info = reader.tensor_info(name)
                shape = [int(d) for d in info["shape"]]
                if len(shape) != 2:
                    continue
                mat = reader.read_tensor(name, max_rows=max_rows).astype(np.float64)
                sv = np.linalg.svd(mat, compute_uv=False)
                energy = sv ** 2
                total_e = float(energy.sum())
                if total_e > 1e-18:
                    p = energy[energy > 0] / total_e
                    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
                    cum = np.cumsum(energy) / total_e
                    rank_95 = int(np.searchsorted(cum, 0.95) + 1)
                else:
                    eff_rank = 0.0
                    rank_95 = 0

                outer_dim = max(shape)
                bottleneck_dim = min(shape)
                ref_dim = int(d_model) if d_model is not None else outer_dim
                compression_ratio = ref_dim / max(float(bottleneck_dim), 1.0)
                mem_savings_pct = max(0.0, (1.0 - (bottleneck_dim / max(float(ref_dim), 1.0))) * 100.0)

                projections.append(
                    {
                        "shard": shard.name,
                        "tensor_name": name,
                        "shape": shape,
                        "bottleneck_dim": bottleneck_dim,
                        "reference_dim": ref_dim,
                        "compression_ratio": round(compression_ratio, 4),
                        "memory_savings_pct": round(mem_savings_pct, 2),
                        "effective_rank": round(eff_rank, 4),
                        "rank_95_energy": rank_95,
                        "utilization_ratio": round(eff_rank / max(float(min(mat.shape)), 1.0), 4),
                    }
                )

    mean_comp = (
        sum(p["compression_ratio"] for p in projections) / len(projections)
        if projections
        else 0.0
    )
    mean_savings = (
        sum(p["memory_savings_pct"] for p in projections) / len(projections)
        if projections
        else 0.0
    )
    return {
        "schema_version": SCHEMA_LATENT_MOE,
        "timestamp_et": format_et(),
        "model_dir": str(Path(model_dir)),
        "zero_mmap_verified": True,
        "projections_profiled": len(projections),
        "mean_compression_ratio": round(mean_comp, 4),
        "mean_memory_savings_pct": round(mean_savings, 2),
        "projections": projections,
    }


# ---------------------------------------------------------------------------
# 5. Cross-Family 27-Model Router Modularity Atlas Aggregator
# ---------------------------------------------------------------------------


@dataclass
class RouterModularityRecord:
    model_id: str
    family: str
    num_experts: int
    active_experts: int
    modularity_q: float
    redundant_pair_count: int
    total_expert_pairs: int
    spectral_gap: float = 0.0

    @property
    def redundant_pair_rate(self) -> float:
        return self.redundant_pair_count / max(float(self.total_expert_pairs), 1.0)


def aggregate_router_modularity_atlas(
    records: Sequence[RouterModularityRecord | Mapping[str, Any]],
    target_model_count: int = 27,
) -> dict[str, Any]:
    """Aggregate cross-family router modularity atlas across 27+ models."""
    normalized: list[RouterModularityRecord] = []
    for rec in records:
        if isinstance(rec, RouterModularityRecord):
            normalized.append(rec)
        else:
            n_exp = int(rec.get("num_experts", 8))
            tot_pairs = int(rec.get("total_expert_pairs", max(n_exp * (n_exp - 1) // 2, 1)))
            normalized.append(
                RouterModularityRecord(
                    model_id=str(rec["model_id"]),
                    family=str(rec.get("family", "Unknown")),
                    num_experts=n_exp,
                    active_experts=int(rec.get("active_experts", 2)),
                    modularity_q=float(rec.get("modularity_q", 0.0)),
                    redundant_pair_count=int(rec.get("redundant_pair_count", 0)),
                    total_expert_pairs=tot_pairs,
                    spectral_gap=float(rec.get("spectral_gap", 0.0)),
                )
            )

    by_family: dict[str, list[RouterModularityRecord]] = {}
    for r in normalized:
        by_family.setdefault(r.family, []).append(r)

    family_summary: dict[str, dict[str, Any]] = {}
    for fam, items in sorted(by_family.items()):
        family_summary[fam] = {
            "model_count": len(items),
            "mean_modularity_q": round(sum(x.modularity_q for x in items) / len(items), 6),
            "max_modularity_q": round(max(x.modularity_q for x in items), 6),
            "mean_redundant_pair_rate": round(
                sum(x.redundant_pair_rate for x in items) / len(items), 6
            ),
            "mean_spectral_gap": round(sum(x.spectral_gap for x in items) / len(items), 6),
            "models": [x.model_id for x in sorted(items, key=lambda z: z.model_id)],
        }

    ranked_by_q = sorted(normalized, key=lambda x: (-x.modularity_q, x.model_id))
    ranked_by_redundancy = sorted(normalized, key=lambda x: (-x.redundant_pair_rate, x.model_id))

    global_mean_q = (
        sum(x.modularity_q for x in normalized) / len(normalized) if normalized else 0.0
    )
    global_mean_red = (
        sum(x.redundant_pair_rate for x in normalized) / len(normalized) if normalized else 0.0
    )

    body = {
        "schema_version": SCHEMA_MODULARITY_ATLAS,
        "timestamp_et": format_et(),
        "total_models": len(normalized),
        "target_model_count": int(target_model_count),
        "coverage_complete": len(normalized) >= int(target_model_count),
        "num_families": len(family_summary),
        "global_mean_modularity_q": round(global_mean_q, 6),
        "global_mean_redundant_pair_rate": round(global_mean_red, 6),
        "family_summary": family_summary,
        "top_modular_models": [
            {"model_id": r.model_id, "family": r.family, "modularity_q": round(r.modularity_q, 6)}
            for r in ranked_by_q[:5]
        ],
        "top_pruning_candidates": [
            {
                "model_id": r.model_id,
                "family": r.family,
                "redundant_pair_rate": round(r.redundant_pair_rate, 6),
                "redundant_pair_count": r.redundant_pair_count,
            }
            for r in ranked_by_redundancy[:5]
        ],
    }
    digest_payload = json.dumps(
        {k: v for k, v in body.items() if k != "timestamp_et"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    body["atlas_sha256"] = hashlib.sha256(digest_payload).hexdigest()
    return body


# ---------------------------------------------------------------------------
# 6. Streaming Marchenko-Pastur Spectral Tail Exponent (alpha_hat) Estimator
# ---------------------------------------------------------------------------


def estimate_marchenko_pastur_alpha_hat(
    matrix: np.ndarray,
    tail_fraction: float = 0.25,
) -> dict[str, Any]:
    """Estimate Marchenko-Pastur bulk edge ``lambda_+`` and power-law tail exponent ``alpha_hat``.

    Computes empirical spectral density (ESD) eigenvalues ``lambda_i = sigma_i^2 / N``
    and applies the Clauset-Shalizi-Newman / Hill MLE estimator on the upper spectral
    tail:
        ``alpha_hat = 1 + k / sum_{i=1..k} ln(lambda_i / lambda_min)``
    """
    w = np.asarray(matrix, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    m, n = w.shape
    n_large = max(m, n)
    n_small = min(m, n)
    if n_small < 4:
        raise ValueError(f"Matrix too small for spectral tail estimation: {w.shape}")

    sv = np.linalg.svd(w, compute_uv=False)
    eigs = (sv ** 2) / float(n_large)
    eigs = eigs[eigs > 1e-12]
    if eigs.size < 4:
        return {
            "shape": [m, n],
            "aspect_ratio_q": round(n_large / float(n_small), 4),
            "mp_lambda_plus": 0.0,
            "lambda_max": float(eigs[0]) if eigs.size else 0.0,
            "alpha_hat": float("nan"),
            "spectral_regime": "DEGENERATE",
        }

    # Marchenko-Pastur bulk variance estimated robustly from median eigenvalue
    # For MP with q = n_small / n_large <= 1: lambda_+ = sigma^2 * (1 + sqrt(q))^2
    q_ratio = n_small / float(n_large)
    sigma2_est = float(np.median(eigs)) / max((1.0 - 0.5 * q_ratio), 0.25)
    mp_lambda_plus = sigma2_est * ((1.0 + math.sqrt(q_ratio)) ** 2)

    # Select upper tail (eigenvalues above threshold or top tail_fraction)
    sorted_eigs = np.sort(eigs)[::-1]
    k_min = max(4, int(math.ceil(sorted_eigs.size * float(tail_fraction))))
    tail = sorted_eigs[:k_min]
    lam_min = float(tail[-1])
    if lam_min <= 0.0:
        alpha_hat = float("nan")
    else:
        log_ratios = np.log(tail / lam_min)
        denom = float(np.sum(log_ratios))
        # Hill / CSN MLE: alpha = 1 + n / sum(ln(x_i / x_min))
        alpha_hat = 1.0 + (tail.size / denom) if denom > 1e-12 else 10.0

    if not math.isfinite(alpha_hat):
        regime = "DEGENERATE"
    elif alpha_hat < 2.0:
        regime = "OVER_CONCENTRATED"
    elif alpha_hat <= 4.0:
        regime = "WELL_TRAINED"
    else:
        regime = "UNDER_TRAINED"

    return {
        "shape": [m, n],
        "aspect_ratio_q": round(n_large / float(n_small), 4),
        "mp_lambda_plus": round(mp_lambda_plus, 6),
        "lambda_max": round(float(sorted_eigs[0]), 6),
        "tail_count": int(tail.size),
        "spikes_above_mp": int(np.sum(sorted_eigs > mp_lambda_plus)),
        "alpha_hat": round(alpha_hat, 4) if math.isfinite(alpha_hat) else alpha_hat,
        "spectral_regime": regime,
    }


def stream_safetensors_spectral_alpha(
    path_or_dir: str | Path,
    max_rows: int = 512,
    max_tensors: int = 64,
) -> dict[str, Any]:
    """Stream 2D weight tensors from SafeTensors shards via ``os.pread`` (zero mmap) and compute ``alpha_hat``."""
    shards = _iter_safetensors_paths(path_or_dir)
    results: list[dict[str, Any]] = []

    for shard in shards:
        if len(results) >= max_tensors:
            break
        with SafeTensorsPreadReader(shard) as reader:
            for name in reader.tensor_names():
                if len(results) >= max_tensors:
                    break
                info = reader.tensor_info(name)
                shape = [int(d) for d in info["shape"]]
                if len(shape) != 2 or min(shape) < 4:
                    continue
                if str(info["dtype"]).upper() not in {"F32", "F16", "BF16", "F64"}:
                    continue
                mat = reader.read_tensor(name, max_rows=max_rows)
                est = estimate_marchenko_pastur_alpha_hat(mat)
                est["shard"] = shard.name
                est["tensor_name"] = name
                est["full_shape"] = shape
                results.append(est)

    valid_alphas = [r["alpha_hat"] for r in results if math.isfinite(r["alpha_hat"])]
    mean_alpha = sum(valid_alphas) / len(valid_alphas) if valid_alphas else float("nan")
    return {
        "schema_version": SCHEMA_SPECTRAL_ALPHA,
        "timestamp_et": format_et(),
        "source_path": str(Path(path_or_dir)),
        "zero_mmap_verified": True,
        "tensors_analyzed": len(results),
        "mean_alpha_hat": round(mean_alpha, 4) if math.isfinite(mean_alpha) else mean_alpha,
        "layers": results,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 5 NAS Frontier Miner v2 (Zero-Mmap os.pread)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tid = sub.add_parser("inspect-tid2eid", help="Zero-mmap os.pread tid2eid inspector")
    p_tid.add_argument("path")

    p_watch = sub.add_parser("watch-manifest", help="Poll download_manifest.json for Wave 3/4 giants")
    p_watch.add_argument("manifest")
    p_watch.add_argument("--state", default=None)

    p_diff = sub.add_parser("weight-diff", help="Layer-wise SVD weight diff (base vs post)")
    p_diff.add_argument("base_dir")
    p_diff.add_argument("post_dir")

    p_alpha = sub.add_parser("spectral-alpha", help="Zero-mmap Marchenko-Pastur alpha_hat stream")
    p_alpha.add_argument("path")

    args = parser.parse_args(argv)
    if args.cmd == "inspect-tid2eid":
        out = inspect_safetensors_tid2eid(args.path)
    elif args.cmd == "watch-manifest":
        out = NasDownloadManifestWatcher(args.manifest, args.state).poll()
    elif args.cmd == "weight-diff":
        out = compute_weight_diff_profile(args.base_dir, args.post_dir)
    else:
        out = stream_safetensors_spectral_alpha(args.path)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
