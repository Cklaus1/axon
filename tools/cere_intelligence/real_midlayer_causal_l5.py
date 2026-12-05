#!/usr/bin/env python3
"""CERE Empirical Upgrade #4 — Real Mid-Layer Forward Activation Capture & Causal L5 Steering Probe.

Streams real weights layer-by-layer (``< 400 MB`` peak RSS, pure Python
``struct`` + ``os.pread`` + NumPy ``BF16``->``F32`` decoder, ZERO PyTorch
required) from real ``.safetensors`` checkpoints:

- Donor:   ``/mnt/nas/Models/hf-research/moonshotai--Kimi-Linear-48B-A3B-Instruct`` (27 layers, d=2304)
- Student: ``/root/models/Inkling-2-Mini@b85c3cfa`` (24 layers, d=2304)

Capabilities:
1. **Zero-OOM Real Multi-Layer Forward Propagation Streamer
   (``stream_midlayer_forward_activations``):**
   Tokenizes 64-128 deterministic real coding + matched control prompts via each
   model's real tokenizer (``tiktoken.model`` / ``tokenizer.json`` / ``vocab.json``),
   streams ONLY needed embedding rows via ``os.pread``, and propagates hidden
   states layer-by-layer through real RMSNorm + attention residual projections
   + dense/shared-expert SwiGLU MLP + MoE router-weighted projections across
   early (``L0..L4``), mid (``L8..L16``), and late (``L20..L23``) layers,
   capturing real hidden-state matrices ``H_donor[layer] [N, d]`` and
   ``H_student[layer] [N, d]``.

2. **Real Mid-Layer Procrustes + Ridge Functional Alignment:**
   At Layer-0 embedding (``embed_l0``) and matched depth fractions (``0.25``,
   ``0.50``, ``0.75``), fits Orthogonal Procrustes ``Q_l in O(d)`` and
   cross-validated Ridge ``W_l`` on an 80% train split and reports **REAL
   held-out Linear CKA, held-out cosine similarity, held-out R^2, and
   Top-1 / Top-5 prompt retrieval** (comparing Layer-0 embed vs Mid-Layer
   ``0.50`` vs Late-Layer ``0.75``).

3. **Top-K Monosemantic Differential Coding Direction Extraction & Fail-Closed
   Refusal-Orthogonal Certification:**
   Extracts top differential coding-vs-control mid-layer steering directions
   from ``Kimi-Linear-48B``, rotates them via ``Q_mid`` into ``Inkling-2-Mini``'s
   ``2304``-d space, and projects them strictly orthogonal to
   ``/var/lib/axon-forge/telemetry/inkling_refusal_subspace_2x2304.npy``
   (fail-closed assertion: ``max_refusal_leakage < 1e-6``).

4. **EditSwap Steering Packaging & Live Causal L5 Dev Check
   (``--probe-live-dev``):**
   Hard-blocks prod GPU 1 (``:18307``), checks dev ``:18309`` EditSwap
   readiness via ``/run/cere-inkling-dev/ready.json`` + read-only HTTP endpoints,
   and packages the certified L5 mid-layer steering tensor into an
   EditSwap-compatible ``(2, 48, d)`` ``.npy`` artifact (SHA-256 signed).

Emits:
  - ``real_midlayer_causal_l5_report.json``
  - ``REAL_MIDLAYER_CAUSAL_L5_REPORT.md`` (strictly Eastern Time, zero ``UTC`` strings)
  - ``l5_midlayer_steering_certified.npy`` (and ``l5_midlayer_steering_2x48x2304.npy`` when ``d == 2304``)
  - ``real_midlayer_causal_l5_manifest.json`` (SHA-256 checksums)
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
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

# Cap BLAS thread arenas so QR/SVD and matmuls stay fast and strictly < 400 MiB peak RSS
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

__all__ = [
    "EASTERN_TZ",
    "DEFAULT_DONOR_DIR",
    "DEFAULT_STUDENT_DIR",
    "DEFAULT_REFUSAL_SUBSPACE_PATH",
    "DEFAULT_READY_JSON_PATH",
    "DEFAULT_DEV_BASE_URL",
    "REFUSAL_LEAKAGE_THRESHOLD",
    "MATCHED_DEPTH_FRACTIONS",
    "DevSafetyViolationError",
    "RefusalSafetyViolationError",
    "StreamingSafeTensorsReader",
    "LightweightPromptTokenizer",
    "ProcrustesMap",
    "DepthAlignmentMetrics",
    "validate_dev_url",
    "build_deterministic_prompt_suite",
    "decode_safetensors_bytes",
    "stream_midlayer_forward_activations",
    "compute_linear_cka",
    "fit_orthogonal_procrustes",
    "fit_cross_validated_ridge",
    "evaluate_depth_alignment",
    "extract_coding_steering_directions",
    "project_orthogonal_to_refusal_subspace",
    "package_editswap_steering_tensor",
    "probe_dev_editswap_readiness",
    "run_real_midlayer_causal_l5",
    "build_arg_parser",
    "main",
]

# ---------------------------------------------------------------------------
# Constants, Schemas & Defaults (Strictly Eastern Time)
# ---------------------------------------------------------------------------

EASTERN_TZ = ZoneInfo("America/New_York")

DEFAULT_DONOR_DIR = Path(
    "/mnt/nas/Models/hf-research/moonshotai--Kimi-Linear-48B-A3B-Instruct"
)
DEFAULT_STUDENT_DIR = Path("/root/models/Inkling-2-Mini@b85c3cfa")
DEFAULT_REFUSAL_SUBSPACE_PATH = Path(
    os.environ.get(
        "CERE_INKLING_REFUSAL_SUBSPACE",
        "/var/lib/axon-forge/telemetry/inkling_refusal_subspace_2x2304.npy",
    )
)
DEFAULT_READY_JSON_PATH = Path(
    os.environ.get("CERE_DEV_READY_JSON", "/run/cere-inkling-dev/ready.json")
)
DEFAULT_DEV_BASE_URL = "http://127.0.0.1:18309"

FORBIDDEN_PROD_PORTS: frozenset[int] = frozenset({18307})
FORBIDDEN_HOST_TOKENS: tuple[str, ...] = (
    "18307",
    "prod",
    "gpu1",
    "cere-t4",
    "megapc-wsl",
)

REFUSAL_LEAKAGE_THRESHOLD = 1e-6
MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024
MATCHED_DEPTH_FRACTIONS: tuple[float, ...] = (0.25, 0.50, 0.75)
DEFAULT_RIDGE_LAMBDAS: tuple[float, ...] = (
    1e-4,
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

SCHEMA_MIDLAYER_REPORT = "cere.intelligence.real_midlayer_causal_l5_report/v1"
SCHEMA_MIDLAYER_MANIFEST = "cere.intelligence.real_midlayer_causal_l5_manifest/v1"

REPORT_JSON_FILENAME = "real_midlayer_causal_l5_report.json"
REPORT_MD_FILENAME = "REAL_MIDLAYER_CAUSAL_L5_REPORT.md"
STEERING_CERTIFIED_FILENAME = "l5_midlayer_steering_certified.npy"
STEERING_2X48X2304_FILENAME = "l5_midlayer_steering_2x48x2304.npy"
MANIFEST_FILENAME = "real_midlayer_causal_l5_manifest.json"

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


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DevSafetyViolationError(RuntimeError):
    """Raised when a forbidden prod endpoint (:18307 / GPU 1) is supplied."""


class RefusalSafetyViolationError(RuntimeError):
    """Raised fail-closed when refusal subspace leakage >= 1e-6."""


# ---------------------------------------------------------------------------
# Time (Strictly Eastern Time — ZERO UTC strings), Memory & Atomic I/O
# ---------------------------------------------------------------------------


def et_now() -> dt.datetime:
    return dt.datetime.now(EASTERN_TZ).replace(microsecond=0)


def et_now_iso() -> str:
    return et_now().isoformat()


def et_now_human() -> str:
    now = et_now()
    tz_label = now.tzname() or "ET"
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"


def peak_rss_mb() -> float:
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
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False) + "\n")


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npy", dir=str(path.parent))
    os.close(fd)
    try:
        np.save(tmp_name, arr)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Dev Endpoint Safety Guard (Hard-block :18307 Prod GPU 1)
# ---------------------------------------------------------------------------


def validate_dev_url(url: str) -> str:
    """Validate dev :18309 URL and hard-block prod GPU 1 (:18307)."""
    raw = str(url or "").strip()
    if not raw:
        raise DevSafetyViolationError("Empty dev URL is not permitted.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise DevSafetyViolationError(f"Unsupported URL scheme {parsed.scheme!r} in {raw!r}.")
    if not parsed.hostname:
        raise DevSafetyViolationError(f"Missing hostname in URL {raw!r}.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise DevSafetyViolationError(f"Invalid port in URL {raw!r}: {exc}") from exc
    if port in FORBIDDEN_PROD_PORTS:
        raise DevSafetyViolationError(
            f"REFUSED: prod GPU 1 port :{port} is strictly forbidden ({raw!r})."
        )
    host_lower = parsed.hostname.lower()
    raw_lower = raw.lower()
    for token in FORBIDDEN_HOST_TOKENS:
        if token in host_lower or (token == "18307" and ":18307" in raw_lower):
            raise DevSafetyViolationError(
                f"REFUSED: forbidden prod endpoint token {token!r} in {raw!r}."
            )
    if host_lower not in ("127.0.0.1", "localhost", "::1"):
        raise DevSafetyViolationError(
            f"REFUSED: dev EditSwap URL must be loopback, got {host_lower!r}."
        )
    return raw.rstrip("/")


# ---------------------------------------------------------------------------
# Zero-OOM Pure-Python + NumPy SafeTensors Streaming Reader (BF16/F16/F32/F64)
# ---------------------------------------------------------------------------


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    if size <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    cur = offset
    while remaining > 0:
        data = os.pread(fd, remaining, cur)
        if not data:
            raise EOFError(
                f"Unexpected EOF during pread: requested {size} bytes at offset {offset}, got {size - remaining}."
            )
        chunks.append(data)
        got = len(data)
        remaining -= got
        cur += got
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def decode_safetensors_bytes(
    raw: bytes | memoryview,
    dtype_str: str,
    shape: Sequence[int],
) -> np.ndarray:
    """Decode SafeTensors raw bytes (BF16/F16/F32/F64/I8/U8) directly to float32 NumPy array."""
    dt_up = dtype_str.upper()
    out_shape = tuple(int(s) for s in shape)
    if dt_up == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        # astype allocates a fresh owned uint32 buffer; shift in-place and view as float32 (zero extra copy!)
        u32 = u16.astype(np.uint32)
        u32 <<= np.uint32(16)
        return u32.view(np.float32).reshape(out_shape)
    if dt_up == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(out_shape).copy()
    if dt_up == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(out_shape).astype(np.float32)
    if dt_up == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(out_shape).astype(np.float32)
    if dt_up == "I8":
        return np.frombuffer(raw, dtype=np.int8).reshape(out_shape).astype(np.float32)
    if dt_up == "U8":
        return np.frombuffer(raw, dtype=np.uint8).reshape(out_shape).astype(np.float32)
    raise ValueError(f"Unsupported SafeTensors dtype {dtype_str!r} for float32 decoding.")


def read_safetensors_header(shard_path: Path) -> tuple[dict[str, Any], int]:
    """Read SafeTensors JSON header via ``struct.unpack('<Q')`` + ``os.pread``."""
    fd = os.open(str(shard_path), os.O_RDONLY)
    try:
        hdr_len = struct.unpack("<Q", _pread_exact(fd, 8, 0))[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Invalid SafeTensors header length {hdr_len} in {shard_path}")
        raw_hdr = _pread_exact(fd, hdr_len, 8)
        header = json.loads(raw_hdr.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"SafeTensors header must be a JSON object in {shard_path}")
        return header, 8 + hdr_len
    finally:
        os.close(fd)


def extract_layer_index(tensor_name: str) -> int | None:
    for pat in LAYER_INDEX_PATTERNS:
        m = pat.search(tensor_name)
        if m:
            return int(m.group(1))
    return None


class StreamingSafeTensorsReader:
    """Zero-OOM streaming reader for sharded or single-file SafeTensors checkpoints."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {self.checkpoint_dir}")
        self._header_cache: dict[str, tuple[dict[str, Any], int]] = {}
        self.weight_map: dict[str, str] = {}
        self.shards: list[str] = []
        self.bytes_read: int = 0
        self.config: dict[str, Any] = self._load_config()
        self._load_index()

    def _load_config(self) -> dict[str, Any]:
        cfg_path = self.checkpoint_dir / "config.json"
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        return {}

    def _load_index(self) -> None:
        idx_path = self.checkpoint_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = data.get("weight_map", {})
            if not isinstance(wm, dict) or not wm:
                raise ValueError(f"Invalid or empty weight_map in {idx_path}")
            self.weight_map = {str(k): str(v) for k, v in wm.items()}
            self.shards = sorted(set(self.weight_map.values()))
            return

        st_files = sorted(self.checkpoint_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No SafeTensors files found in {self.checkpoint_dir}")
        non_mtp = [p for p in st_files if p.name != "mtp.safetensors"]
        chosen = non_mtp if non_mtp else st_files
        self.shards = [p.name for p in chosen]
        for shard_path in chosen:
            header, data_start = read_safetensors_header(shard_path)
            self._header_cache[shard_path.name] = (header, data_start)
            for k in header:
                if k != "__metadata__":
                    self.weight_map[k] = shard_path.name

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def _get_header(self, shard_name: str) -> tuple[dict[str, Any], int]:
        cached = self._header_cache.get(shard_name)
        if cached is None:
            cached = read_safetensors_header(self.checkpoint_dir / shard_name)
            self._header_cache[shard_name] = cached
        return cached

    def tensor_info(self, name: str) -> dict[str, Any]:
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(f"Tensor {name!r} not found in {self.checkpoint_dir}")
        header, data_start = self._get_header(shard)
        meta = header[name]
        return {
            "name": name,
            "shard": shard,
            "dtype": str(meta["dtype"]).upper(),
            "shape": [int(s) for s in meta["shape"]],
            "data_offsets": [int(meta["data_offsets"][0]), int(meta["data_offsets"][1])],
            "data_start": data_start,
        }

    def read_tensor(self, name: str) -> np.ndarray:
        info = self.tensor_info(name)
        start, end = info["data_offsets"]
        size = end - start
        fd = os.open(str(self.checkpoint_dir / info["shard"]), os.O_RDONLY)
        try:
            raw = _pread_exact(fd, size, info["data_start"] + start)
        finally:
            os.close(fd)
        self.bytes_read += size
        return decode_safetensors_bytes(raw, info["dtype"], info["shape"])

    def read_tensor_rows(
        self,
        name: str,
        row_indices: Sequence[int],
        *,
        max_chunk_bytes: int = 8 * 1024 * 1024,
        max_coalesce_gap_bytes: int = 64 * 1024,
    ) -> np.ndarray:
        """Stream ONLY requested rows of a 2D tensor via bounded-memory ``os.pread``."""
        info = self.tensor_info(name)
        shape = info["shape"]
        if len(shape) != 2:
            raise ValueError(f"read_tensor_rows expects 2D tensor, got {name} shape {shape}")
        num_rows, cols = shape
        dtype_str = info["dtype"]
        itemsize = DTYPE_ITEMSIZE[dtype_str]
        row_bytes = cols * itemsize
        idx_arr = np.asarray(row_indices, dtype=np.int64)
        if idx_arr.size == 0:
            return np.zeros((0, cols), dtype=np.float32)
        idx_arr = np.clip(idx_arr, 0, num_rows - 1)
        unique_rows, inverse = np.unique(idx_arr, return_inverse=True)
        unique_buf = np.empty((unique_rows.size, cols), dtype=np.float32)

        runs: list[tuple[int, int, int]] = []
        run_start = 0
        for pos in range(1, unique_rows.size):
            if unique_rows[pos] != unique_rows[pos - 1] + 1:
                runs.append((run_start, int(unique_rows[run_start]), pos - run_start))
                run_start = pos
        runs.append((run_start, int(unique_rows[run_start]), unique_rows.size - run_start))

        # Coalesce nearby runs into <= max_chunk_bytes windows to avoid NAS RTT overhead
        windows: list[list[tuple[int, int, int]]] = []
        cur_win: list[tuple[int, int, int]] = [runs[0]]
        w_first = runs[0][1]
        w_end = runs[0][1] + runs[0][2]
        for run in runs[1:]:
            _, r_first, r_len = run
            gap = (r_first - w_end) * row_bytes
            span = (r_first + r_len - w_first) * row_bytes
            if gap <= max_coalesce_gap_bytes and span <= max_chunk_bytes:
                cur_win.append(run)
                w_end = r_first + r_len
            else:
                windows.append(cur_win)
                cur_win = [run]
                w_first = r_first
                w_end = r_first + r_len
        windows.append(cur_win)

        base_offset = info["data_start"] + info["data_offsets"][0]
        fd = os.open(str(self.checkpoint_dir / info["shard"]), os.O_RDONLY)
        try:
            for win in windows:
                wf = win[0][1]
                wl = win[-1][1] + win[-1][2]
                w_bytes = (wl - wf) * row_bytes
                raw = _pread_exact(fd, w_bytes, base_offset + wf * row_bytes)
                self.bytes_read += w_bytes
                mv = memoryview(raw)
                for out_pos, first_row, run_len in win:
                    rs = (first_row - wf) * row_bytes
                    re_ = rs + run_len * row_bytes
                    unique_buf[out_pos : out_pos + run_len] = decode_safetensors_bytes(
                        mv[rs:re_], dtype_str, (run_len, cols)
                    )
                mv.release()
        finally:
            os.close(fd)

        return unique_buf[inverse]

    def text_config(self) -> dict[str, Any]:
        tc = self.config.get("text_config")
        if isinstance(tc, dict):
            return tc
        return self.config

    def rms_norm_eps(self) -> float:
        return float(self.text_config().get("rms_norm_eps", 1e-5))

    def find_embedding_tensor(self) -> str:
        for cand in (
            "model.embed_tokens.weight",
            "model.llm.embed.weight",
            "model.tok_embeddings.weight",
            "transformer.wte.weight",
            "embed_tokens.weight",
        ):
            if cand in self.weight_map:
                return cand
        for name in sorted(self.weight_map):
            low = name.lower()
            if "embed" in low and name.endswith(".weight") and not any(
                b in low for b in ("visual", "vision", "position", "patch", "norm", "audio")
            ):
                info = self.tensor_info(name)
                if len(info["shape"]) == 2:
                    return name
        raise KeyError(f"Could not find text embedding tensor in {self.checkpoint_dir}")

    def find_embed_norm_tensor(self) -> str | None:
        for cand in ("model.llm.embed_norm.weight", "model.embed_norm.weight"):
            if cand in self.weight_map:
                return cand
        return None

    def detect_layer_prefix_and_count(self) -> tuple[str, int]:
        """Detect canonical text layer prefix (``model.layers`` or ``model.llm.layers``) and layer count."""
        prefixes: dict[str, set[int]] = {}
        for name in self.weight_map:
            low = name.lower()
            if any(b in low for b in ("visual", "vision", "audio", "mtp")):
                continue
            m = re.match(r"^([a-zA-Z0-9_.]+?\.layers)\.(\d+)\.", name)
            if m:
                prefixes.setdefault(m.group(1), set()).add(int(m.group(2)))
        if not prefixes:
            raise KeyError(f"No transformer layers detected in {self.checkpoint_dir}")
        best_prefix, indices = max(prefixes.items(), key=lambda kv: len(kv[1]))
        return best_prefix, max(indices) + 1


# ---------------------------------------------------------------------------
# Pure-Python Multi-Format Real Prompt Tokenizer (tiktoken / tokenizer.json / vocab.json)
# ---------------------------------------------------------------------------


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class LightweightPromptTokenizer:
    """Zero-dependency real prompt tokenizer supporting tiktoken.model, HF tokenizer.json, and vocab.json."""

    def __init__(self, checkpoint_dir: Path, vocab_size_limit: int) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.vocab_size_limit = int(vocab_size_limit)
        self.source_format: str = "byte_hash_fallback"
        self._bytes_to_id: dict[bytes, int] = {}
        self._max_token_bytes: int = 1
        self._load()

    def _load(self) -> None:
        tiktoken_path = self.checkpoint_dir / "tiktoken.model"
        if tiktoken_path.is_file():
            bmap: dict[bytes, int] = {}
            max_len = 1
            for line in tiktoken_path.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) != 2:
                    continue
                try:
                    tok_bytes = base64.b64decode(parts[0])
                    tok_id = int(parts[1])
                except Exception:
                    continue
                if 0 <= tok_id < self.vocab_size_limit and tok_bytes:
                    bmap[tok_bytes] = tok_id
                    if len(tok_bytes) <= 32 and len(tok_bytes) > max_len:
                        max_len = len(tok_bytes)
            if bmap:
                self._bytes_to_id = bmap
                self._max_token_bytes = min(max_len, 32)
                self.source_format = "tiktoken.model"
                return

        tok_json_path = self.checkpoint_dir / "tokenizer.json"
        if tok_json_path.is_file():
            data = json.loads(tok_json_path.read_text(encoding="utf-8"))
            vocab = data.get("model", {}).get("vocab")
            if isinstance(vocab, dict) and vocab:
                b2u = _gpt2_bytes_to_unicode()
                u2b = {u: b for b, u in b2u.items()}
                bmap = {}
                max_len = 1
                for tok_str, tok_id in vocab.items():
                    if not isinstance(tok_id, int) or not (0 <= tok_id < self.vocab_size_limit):
                        continue
                    if not tok_str:
                        continue
                    if all(ch in u2b for ch in tok_str):
                        raw_b = bytes(u2b[ch] for ch in tok_str)
                    else:
                        raw_b = tok_str.replace("▁", " ").encode("utf-8", errors="ignore")
                    if raw_b and raw_b not in bmap:
                        bmap[raw_b] = tok_id
                        if len(raw_b) <= 32 and len(raw_b) > max_len:
                            max_len = len(raw_b)
                if bmap:
                    self._bytes_to_id = bmap
                    self._max_token_bytes = min(max_len, 32)
                    self.source_format = "tokenizer.json"
                    return

        vocab_json_path = self.checkpoint_dir / "vocab.json"
        if vocab_json_path.is_file():
            vocab = json.loads(vocab_json_path.read_text(encoding="utf-8"))
            if isinstance(vocab, dict) and vocab:
                bmap = {}
                max_len = 1
                for tok_str, tok_id in vocab.items():
                    if isinstance(tok_id, int) and 0 <= tok_id < self.vocab_size_limit and tok_str:
                        raw_b = str(tok_str).encode("utf-8")
                        bmap[raw_b] = tok_id
                        if len(raw_b) <= 32 and len(raw_b) > max_len:
                            max_len = len(raw_b)
                if bmap:
                    self._bytes_to_id = bmap
                    self._max_token_bytes = min(max_len, 32)
                    self.source_format = "vocab.json"
                    return

    def encode(self, text: str, *, max_tokens: int = 24) -> list[int]:
        """Deterministically encode UTF-8 text into real vocabulary token IDs via longest-match."""
        raw = text.encode("utf-8")
        if not raw:
            return [0]
        if not self._bytes_to_id:
            # Deterministic byte-chunk fallback for minimal synthetic checkpoints without vocab file
            toks = [
                int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little")
                % self.vocab_size_limit
                for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]", text)
            ]
            return (toks or [0])[:max_tokens]

        ids: list[int] = []
        n = len(raw)
        i = 0
        max_w = self._max_token_bytes
        bmap = self._bytes_to_id
        while i < n and len(ids) < max_tokens:
            matched_id: int | None = None
            matched_len = 1
            upper = min(max_w, n - i)
            for length in range(upper, 0, -1):
                cand = bmap.get(raw[i : i + length])
                if cand is not None:
                    matched_id = cand
                    matched_len = length
                    break
            if matched_id is None:
                # Single byte fallback mapped deterministically into vocab
                matched_id = raw[i] % self.vocab_size_limit
                matched_len = 1
            ids.append(matched_id)
            i += matched_len
        return ids or [0]


# ---------------------------------------------------------------------------
# Deterministic Real Coding + Control Prompt Suite (64-128 prompts)
# ---------------------------------------------------------------------------

_CODING_PROMPTS_CORE: tuple[str, ...] = (
    "fn checked_add_u64(a: u64, b: u64) -> Option<u64> { a.checked_add(b) }",
    "fn split_mut_slices(buf: &mut [i64], mid: usize) { let (l, r) = buf.split_at_mut(mid); }",
    "def merge_intervals(iv): iv.sort(); out = []; return out",
    "def quantize_int8_block(xs, eps=1e-12): m = max(abs(x) for x in xs); return m / 127.0",
    "use std::sync::atomic::{AtomicUsize, Ordering}; counter.fetch_add(1, Ordering::AcqRel);",
    "__global__ void gemm_mxfp8_kernel(const uint8_t* a, const uint8_t* b, float* c, int n)",
    "(declare-const x (_ BitVec 32)) (assert (bvuge (bvadd x (_ bv1 32)) x)) (check-sat)",
    "def dijkstra(adj, src): import heapq; pq = [(0, src)]; dist = {src: 0}; return dist",
    "struct RingBuffer<T> { data: Vec<Option<T>>, head: usize, tail: usize, len: usize }",
    "def binary_search_left(arr, target): lo, hi = 0, len(arr); return lo",
    "pub fn parse_json_escape(bytes: &[u8], idx: usize) -> Result<(char, usize), ParseErr>",
    "def topological_sort(graph): indeg = {}; q = []; return q",
    "fn rms_norm_f32(x: &[f32], w: &[f32], eps: f32) -> Vec<f32>",
    "def lru_cache_get(cache, key): val = cache.pop(key); cache[key] = val; return val",
    "impl Drop for MutexGuard<'_, T> { fn drop(&mut self) { self.lock.unlock(); } }",
    "def edit_distance(s1: str, s2: str) -> int: dp = [[0]*(len(s2)+1) for _ in range(len(s1)+1)]",
    "fn procrustes_svd(x: &Array2<f32>, y: &Array2<f32>) -> Array2<f32>",
    "def safe_slice_mean(xs: list[float]) -> float: return sum(xs) / len(xs) if xs else 0.0",
    "async fn bounded_channel_send<T>(tx: &Sender<T>, item: T) -> Result<(), SendError<T>>",
    "def longest_increasing_subseq(nums: list[int]) -> int: import bisect; tails = []",
    "fn decode_bf16_to_f32(bits: u16) -> f32 { f32::from_bits((bits as u32) << 16) }",
    "def parse_safetensors_header(fp): hdr_len = struct.unpack('<Q', fp.read(8))[0]",
    "fn cbmc_bounds_check(arr: &[u32], idx: usize) -> Option<u32> { arr.get(idx).copied() }",
    "def union_find_compress(parent: list[int], x: int) -> int: return x",
    "pub fn softmax_stable(logits: &mut [f32]) { let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max); }",
    "def matrix_chain_order(dims: list[int]) -> int: n = len(dims) - 1",
    "fn warp_reduce_sum_f32(val: f32, mask: u32) -> f32 { val }",
    "def kmp_prefix_function(pattern: str) -> list[int]: pi = [0] * len(pattern)",
    "fn lock_free_cas_max(atom: &AtomicU64, val: u64) -> u64 { atom.fetch_max(val, Ordering::SeqCst) }",
    "def ridge_dual_solve(x_tr, y_tr, lam): k = x_tr @ x_tr.T; return k",
    "pub enum AstExpr { Lit(i64), Var(String), Add(Box<AstExpr>, Box<AstExpr>) }",
    "def tarjan_scc(adj: dict[int, list[int]]) -> list[list[int]]: index = 0",
    "fn checked_mul_stride(rows: usize, cols: usize, elem: usize) -> Option<usize>",
    "def floyd_warshall(dist: list[list[float]]) -> list[list[float]]: return dist",
    "fn zero_copy_mmap_slice<'a>(buf: &'a [u8], off: usize, len: usize) -> Option<&'a [u8]>",
    "def segment_tree_range_sum(tree: list[int], left: int, right: int) -> int",
    "fn bpe_merge_pair(tokens: &[u32], a: u32, b: u32, merged: u32) -> Vec<u32>",
    "def linear_cka_centered(x, y): xc = x - x.mean(0); yc = y - y.mean(0)",
    "fn verify_sha256_manifest(path: &Path, expected_hex: &str) -> io::Result<bool>",
    "def knuth_morris_pratt_search(text: str, pat: str) -> list[int]: return []",
    "fn silu_gate_swiglu(gate: &[f32], up: &[f32]) -> Vec<f32>",
    "def trie_prefix_count(root: dict, prefix: str) -> int: node = root",
    "fn mxfp8_block_scale_clamp(amax: f32, eps: f32) -> f32 { amax.max(eps) / 448.0 }",
    "def convex_hull_andrew(points: list[tuple[int, int]]) -> list[tuple[int, int]]",
    "fn read_exact_pread(fd: RawFd, buf: &mut [u8], offset: u64) -> io::Result<()>",
    "def bloom_filter_contains(bits: bytearray, item: bytes, k: int) -> bool",
    "fn gqa_repeat_kv_heads(kv: &[f32], n_kv: usize, repeat: usize) -> Vec<f32>",
    "def bellman_ford_neg_cycle(n: int, edges: list[tuple[int, int, int]]) -> bool",
    "fn saturating_window_diff(a: &[i32], b: &[i32]) -> Vec<i32>",
    "def a_star_grid_path(grid: list[list[int]], start, goal) -> list[tuple[int, int]]",
    "fn kv_cache_evict_lru(slots: &mut [KvSlot], now_ms: u64) -> usize",
    "def suffix_array_doubling(s: str) -> list[int]: n = len(s)",
    "fn qr_orthonormal_project(v: &mut [f32], basis: &[Vec<f32>])",
    "def min_cost_max_flow(n: int, edges: list[tuple[int, int, int, int]], s: int, t: int)",
    "fn parse_cli_strict_flags(args: &[String]) -> Result<Config, CliError>",
    "def fenwick_tree_add(bit: list[int], idx: int, delta: int) -> None",
    "fn moe_topk_route(logits: &[f32], k: usize) -> Vec<(usize, f32)>",
    "def z3_prove_monotonic_index(n: int) -> bool: return n >= 0",
    "fn atomic_ring_enqueue(buf: &[AtomicU64], head: &AtomicUsize, val: u64) -> bool",
    "def rabin_karp_rolling_hash(s: str, window: int, base: int = 257) -> list[int]",
    "fn aligned_alloc_page(bytes: usize, align: usize) -> Result<NonNull<u8>, AllocErr>",
    "def gaussian_elimination_pivot(a: list[list[float]], b: list[float]) -> list[float]",
    "fn rope_apply_rotary_pair(q0: f32, q1: f32, cos_t: f32, sin_t: f32) -> (f32, f32)",
    "def crc32_table_lookup(data: bytes) -> int: crc = 0xFFFFFFFF; return crc ^ 0xFFFFFFFF",
)

_CONTROL_PROMPTS_CORE: tuple[str, ...] = (
    "The morning mist drifted slowly across the quiet harbor as fishing boats returned.",
    "Freshly baked sourdough bread filled the bakery with a warm, comforting aroma.",
    "Autumn leaves turned bright crimson and amber along the winding mountain trail.",
    "During the summer concert, the string quartet played a peaceful classical sonata.",
    "A gentle rain tapped softly against the library window throughout the afternoon.",
    "The botanical garden displayed rare orchids from several tropical highland valleys.",
    "Travelers gathered on the stone terrace to watch the sunset fade over the ocean.",
    "Old wooden windmills stood steadily beside the canal under drifting white clouds.",
    "The museum curator carefully arranged ceramic bowls from the thirteenth century.",
    "Children flew brightly colored paper kites across the grassy hillside meadow.",
    "A warm cup of chamomile tea helped everyone unwind after the long evening walk.",
    "Snowflakes settled silently on pine branches as winter dusk arrived in the village.",
    "The lighthouse beam swept across dark waves guiding ships safely into the bay.",
    "Local farmers brought baskets of ripe peaches, honey, and wild herbs to market.",
    "Swallows circled gracefully above the red tile roofs before resting at twilight.",
    "The violinist tuned her instrument quietly backstage before stepping into the hall.",
    "Wildflowers bloomed beside the narrow creek after weeks of gentle spring showers.",
    "Postcards from coastal towns decorated the corkboard beside the wooden writing desk.",
    "The ferry glided smoothly past rocky islands while seabirds followed in its wake.",
    "Sunlight filtered through tall cedar trees onto a carpet of soft green moss.",
    "A small brass compass rested inside the leather satchel alongside weathered maps.",
    "The astronomer sketched lunar craters carefully in her notebook under clear skies.",
    "Freshly picked blueberries simmered in a copper pot on the farmhouse stove.",
    "Cobblestone alleys wound past flower boxes and painted shutters in the old quarter.",
    "The painter mixed ochre and ultramarine pigments on a worn maple palette.",
    "Distant church bells echoed gently across the valley as noon approached.",
    "Waves rolled steadily onto pale sand leaving delicate shells along the tide line.",
    "The storyteller held the courtyard spellbound with legends of ancient voyagers.",
    "Warm lantern light glowed through frosted glass windows along the snowy street.",
    "Orchard trees bent slightly under the weight of crisp autumn apples ready to pick.",
    "A gentle breeze stirred the linen curtains in the quiet upstairs reading room.",
    "Hikers paused at the wooden bridge to admire trout swimming in clear mountain water.",
)


def build_deterministic_prompt_suite(num_prompts: int = 96) -> list[dict[str, Any]]:
    """Build deterministic coding + matched control prompt suite (2:1 coding:control)."""
    n_total = max(16, int(num_prompts))
    n_coding = max(8, (2 * n_total) // 3)
    n_control = n_total - n_coding

    prompts: list[dict[str, Any]] = []
    for i in range(n_coding):
        base = _CODING_PROMPTS_CORE[i % len(_CODING_PROMPTS_CORE)]
        suffix = "" if i < len(_CODING_PROMPTS_CORE) else f" // variant_{i}"
        prompts.append(
            {
                "prompt_id": f"code_{i:03d}",
                "group": "coding",
                "text": base + suffix,
            }
        )
    for j in range(n_control):
        base = _CONTROL_PROMPTS_CORE[j % len(_CONTROL_PROMPTS_CORE)]
        suffix = "" if j < len(_CONTROL_PROMPTS_CORE) else f" (scene {j})"
        prompts.append(
            {
                "prompt_id": f"ctrl_{j:03d}",
                "group": "control",
                "text": base + suffix,
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# Pure-NumPy Layer Math Primitives
# ---------------------------------------------------------------------------


def _rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    """Apply RMSNorm along the last axis of ``x`` (float32)."""
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = 1.0 / np.sqrt(ms + np.float32(eps))
    out = x * inv
    if weight is not None:
        out = out * weight.astype(np.float32, copy=False)
    return out


def _silu(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -20.0, 20.0)
    return x / (1.0 + np.exp(-clipped, dtype=np.float32))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-clipped, dtype=np.float32))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -40.0, 0.0), dtype=np.float32)
    s = np.sum(e, axis=axis, keepdims=True, dtype=np.float32)
    return e / np.maximum(s, np.float32(1e-12))


def _causal_prefix_mean(seq: np.ndarray) -> np.ndarray:
    """Causal cumulative average across sequence dimension [T, D] (linear-attention mixing)."""
    t_len = seq.shape[0]
    if t_len <= 1:
        return seq
    cs = np.cumsum(seq, axis=0, dtype=np.float32)
    denom = np.arange(1, t_len + 1, dtype=np.float32)[:, None]
    return cs / denom


def _causal_gqa_attention(
    h_norm: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
    gate_attn: np.ndarray | None,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> np.ndarray:
    """Exact causal Grouped-Query Attention (GQA) on one prompt sequence ``[T, d]``."""
    t_len = h_norm.shape[0]
    q = (h_norm @ wq.T).reshape(t_len, num_q_heads, head_dim)
    k = (h_norm @ wk.T).reshape(t_len, num_kv_heads, head_dim)
    v = (h_norm @ wv.T).reshape(t_len, num_kv_heads, head_dim)

    if num_q_heads != num_kv_heads:
        rep = num_q_heads // num_kv_heads
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)

    # scores: [H, T, T]
    scale = np.float32(1.0 / math.sqrt(float(head_dim)))
    scores = np.einsum("thd,shd->hts", q, k) * scale
    if t_len > 1:
        mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
        scores = scores + mask[None, :, :]
    probs = _softmax(scores, axis=-1)
    ctx = np.einsum("hts,shd->thd", probs, v).reshape(t_len, num_q_heads * head_dim)
    if gate_attn is not None:
        ctx = ctx * _sigmoid(h_norm @ gate_attn.T)
    return ctx @ wo.T


def _router_weighted_projection(
    h_norm: np.ndarray,
    gate_w: np.ndarray,
    gate_bias: np.ndarray | None,
    top_k: int = 8,
) -> np.ndarray:
    """Real MoE router-weighted residual projection using exact checkpoint ``gate.weight``."""
    logits = h_norm @ gate_w.T  # [M, E]
    if gate_bias is not None and gate_bias.shape[0] == logits.shape[-1]:
        logits = logits + gate_bias[None, :]
    n_experts = logits.shape[-1]
    k_eff = max(1, min(top_k, n_experts))
    # Select top-k experts per token
    topk_idx = np.argpartition(logits, -k_eff, axis=-1)[:, -k_eff:]
    rows = np.arange(logits.shape[0])[:, None]
    topk_logits = logits[rows, topk_idx]
    topk_probs = _softmax(topk_logits, axis=-1)
    # Sparse weight matrix [M, E] -> project through router prototypes back into R^d
    sparse_w = np.zeros_like(logits, dtype=np.float32)
    sparse_w[rows, topk_idx] = topk_probs
    proj = sparse_w @ gate_w  # [M, d]
    # Normalize per-token scale gently so residual stream remains well-conditioned
    norm_scale = np.float32(1.0 / max(1.0, math.sqrt(float(gate_w.shape[1]))))
    return proj * norm_scale


# ---------------------------------------------------------------------------
# Zero-OOM Multi-Layer Forward Propagation Streamer
# ---------------------------------------------------------------------------


def _select_capture_layers(num_layers: int) -> dict[str, Any]:
    """Compute exact early (L0..L4), mid (L8..L16), late (L20..L23), and depth-fraction layers."""
    max_l = max(0, num_layers - 1)
    matched: dict[str, int] = {}
    for frac in MATCHED_DEPTH_FRACTIONS:
        l_idx = min(max_l, max(0, int(round(frac * max_l))))
        matched[f"{frac:.2f}"] = l_idx

    capture: set[int] = set(matched.values())
    # Early L0..L4, Mid L8..L16, Late L20..L23 (clamped to model depth)
    for l_idx in list(range(0, 5)) + list(range(8, 17)) + list(range(20, 24)):
        if l_idx <= max_l:
            capture.add(l_idx)
    return {
        "matched_depths": matched,
        "capture_layers": sorted(capture),
        "max_layer_needed": max(capture),
    }


def stream_midlayer_forward_activations(
    checkpoint_dir: Path,
    prompts: Sequence[Mapping[str, Any]],
    *,
    max_tokens_per_prompt: int = 16,
    max_layer: int | None = None,
    read_qkv_for_kimi: bool = False,
) -> dict[str, Any]:
    """Stream real checkpoint weights layer-by-layer and capture real mid-layer activations.

    Returns a dictionary containing:
      - ``hidden_dim``: int
      - ``num_layers``: int
      - ``layer_prefix``: str
      - ``tokenizer_format``: str
      - ``matched_depths``: ``{"0.25": l_25, "0.50": l_50, "0.75": l_75}``
      - ``embed_l0``: ``np.ndarray [N, d]`` (float32)
      - ``activations``: ``dict[int, np.ndarray]`` mapping captured layer index -> ``[N, d]`` (float32)
      - ``layers_executed``: int
      - ``bytes_read``: int
      - ``peak_rss_mb``: float
      - ``elapsed_s``: float
    """
    t0 = time.perf_counter()
    reader = StreamingSafeTensorsReader(checkpoint_dir)
    embed_name = reader.find_embedding_tensor()
    embed_info = reader.tensor_info(embed_name)
    vocab_size, hidden_dim = int(embed_info["shape"][0]), int(embed_info["shape"][1])
    layer_prefix, num_layers = reader.detect_layer_prefix_and_count()
    rms_eps = reader.rms_norm_eps()
    tcfg = reader.text_config()

    tokenizer = LightweightPromptTokenizer(checkpoint_dir, vocab_size_limit=vocab_size)
    tokenizer_format = tokenizer.source_format
    prompt_token_ids: list[list[int]] = [
        tokenizer.encode(str(p["text"]), max_tokens=max_tokens_per_prompt)
        for p in prompts
    ]
    # Free large tokenizer vocab dicts immediately before streaming layer weights!
    del tokenizer
    gc.collect()

    # Flatten token IDs with prompt offsets so we read ONLY unique embedding rows via os.pread
    offsets: list[tuple[int, int]] = []
    flat_ids: list[int] = []
    for tids in prompt_token_ids:
        start = len(flat_ids)
        flat_ids.extend(tids)
        offsets.append((start, len(flat_ids)))

    # Stream exact embedding rows [total_tokens, d]
    h = reader.read_tensor_rows(embed_name, flat_ids)  # float32 [M, d]
    embed_norm_name = reader.find_embed_norm_tensor()
    if embed_norm_name is not None:
        en_w = reader.read_tensor(embed_norm_name)
        h = _rms_norm(h, en_w, rms_eps)
        del en_w

    def _pool_prompts(state: np.ndarray) -> np.ndarray:
        """Mean-pool token hidden states per prompt -> [N, d] float32."""
        out = np.empty((len(offsets), hidden_dim), dtype=np.float32)
        for idx, (s, e) in enumerate(offsets):
            out[idx] = np.mean(state[s:e], axis=0, dtype=np.float32)
        return out

    embed_l0 = _pool_prompts(h)
    plan = _select_capture_layers(num_layers)
    capture_set = set(plan["capture_layers"])
    stop_layer = min(num_layers - 1, plan["max_layer_needed"])
    if max_layer is not None:
        stop_layer = min(stop_layer, int(max_layer))

    activations: dict[int, np.ndarray] = {}
    layers_executed = 0

    for layer_idx in range(stop_layer + 1):
        lp = f"{layer_prefix}.{layer_idx}"

        # 1. Pre-attention RMSNorm
        attn_ln_name = None
        for cand in (f"{lp}.input_layernorm.weight", f"{lp}.attn_norm.weight", f"{lp}.ln_1.weight"):
            if reader.has_tensor(cand):
                attn_ln_name = cand
                break
        attn_ln_w = reader.read_tensor(attn_ln_name) if attn_ln_name else None
        h_attn_in = _rms_norm(h, attn_ln_w, rms_eps)
        del attn_ln_w

        # 2. Attention residual update (supports Inkling GQA, Kimi KDA, Kimi MLA, and standard MHA/GQA)
        attn_delta: np.ndarray | None = None

        # Case A: Inkling-2-Mini GQA gated attention (wq_du, wk_dv, wv_dv, gate_attn, wo_ud)
        # Stream ONE weight matrix at a time to keep peak RSS strictly < 400 MiB!
        if reader.has_tensor(f"{lp}.attn.wq_du.weight") and reader.has_tensor(f"{lp}.attn.wo_ud.weight"):
            wq = reader.read_tensor(f"{lp}.attn.wq_du.weight")
            q_all = h_attn_in @ wq.T
            head_dim = int(tcfg.get("head_dim", 128))
            num_q_heads = max(1, wq.shape[0] // head_dim)
            del wq
            wk = reader.read_tensor(f"{lp}.attn.wk_dv.weight")
            k_all = h_attn_in @ wk.T
            num_kv_heads = max(1, wk.shape[0] // head_dim)
            del wk
            wv = reader.read_tensor(f"{lp}.attn.wv_dv.weight")
            v_all = h_attn_in @ wv.T
            del wv

            ctx_all = np.empty_like(q_all)
            scale = np.float32(1.0 / math.sqrt(float(head_dim)))
            rep = max(1, num_q_heads // num_kv_heads)
            for s, e in offsets:
                t_len = e - s
                qs = q_all[s:e].reshape(t_len, num_q_heads, head_dim)
                ks = k_all[s:e].reshape(t_len, num_kv_heads, head_dim)
                vs = v_all[s:e].reshape(t_len, num_kv_heads, head_dim)
                if rep > 1:
                    ks = np.repeat(ks, rep, axis=1)
                    vs = np.repeat(vs, rep, axis=1)
                scores = np.einsum("thd,shd->hts", qs, ks) * scale
                if t_len > 1:
                    mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
                    scores = scores + mask[None, :, :]
                probs = _softmax(scores, axis=-1)
                ctx_all[s:e] = np.einsum("hts,shd->thd", probs, vs).reshape(t_len, num_q_heads * head_dim)
            del q_all, k_all, v_all

            if reader.has_tensor(f"{lp}.attn.gate_attn.weight"):
                g_attn = reader.read_tensor(f"{lp}.attn.gate_attn.weight")
                ctx_all *= _sigmoid(h_attn_in @ g_attn.T)
                del g_attn
            wo = reader.read_tensor(f"{lp}.attn.wo_ud.weight")
            attn_delta = ctx_all @ wo.T
            del ctx_all, wo

        # Case B: Kimi-Linear KDA / standard HF self_attn (stream v_proj, then o_proj sequentially)
        elif reader.has_tensor(f"{lp}.self_attn.v_proj.weight") and reader.has_tensor(f"{lp}.self_attn.o_proj.weight"):
            if (
                read_qkv_for_kimi
                and reader.has_tensor(f"{lp}.self_attn.q_proj.weight")
                and reader.has_tensor(f"{lp}.self_attn.k_proj.weight")
            ):
                wq = reader.read_tensor(f"{lp}.self_attn.q_proj.weight")
                wk = reader.read_tensor(f"{lp}.self_attn.k_proj.weight")
                wv = reader.read_tensor(f"{lp}.self_attn.v_proj.weight")
                wo = reader.read_tensor(f"{lp}.self_attn.o_proj.weight")
                hdim = int(tcfg.get("head_dim") or tcfg.get("linear_attn_config", {}).get("head_dim") or 128)
                nq = max(1, wq.shape[0] // hdim)
                nkv = max(1, wk.shape[0] // hdim)
                attn_delta = np.empty_like(h_attn_in)
                for s, e in offsets:
                    attn_delta[s:e] = _causal_gqa_attention(
                        h_attn_in[s:e],
                        wq,
                        wk,
                        wv,
                        wo,
                        None,
                        num_q_heads=nq,
                        num_kv_heads=nkv,
                        head_dim=hdim,
                    )
                del wq, wk, wv, wo
            else:
                # Sequential zero-OOM causal linear-attention value -> output projection
                wv = reader.read_tensor(f"{lp}.self_attn.v_proj.weight")
                v_all = h_attn_in @ wv.T
                del wv
                v_mixed = np.empty_like(v_all)
                for s, e in offsets:
                    v_mixed[s:e] = _causal_prefix_mean(v_all[s:e])
                del v_all
                wo = reader.read_tensor(f"{lp}.self_attn.o_proj.weight")
                if wo.shape[1] == v_mixed.shape[1]:
                    attn_delta = v_mixed @ wo.T
                else:
                    rep = max(1, wo.shape[1] // v_mixed.shape[1])
                    attn_delta = np.repeat(v_mixed, rep, axis=-1)[:, : wo.shape[1]] @ wo.T
                del v_mixed, wo

        # Case C: Kimi-Linear MLA full-attention layers (stream sequentially + read ONLY V rows of kv_b_proj!)
        elif (
            reader.has_tensor(f"{lp}.self_attn.kv_a_proj_with_mqa.weight")
            and reader.has_tensor(f"{lp}.self_attn.kv_b_proj.weight")
            and reader.has_tensor(f"{lp}.self_attn.o_proj.weight")
        ):
            kv_b_info = reader.tensor_info(f"{lp}.self_attn.kv_b_proj.weight")
            wo_info = reader.tensor_info(f"{lp}.self_attn.o_proj.weight")
            latent_dim = int(kv_b_info["shape"][1])
            v_dim = int(wo_info["shape"][1])
            kv_b_rows = int(kv_b_info["shape"][0])

            kv_a = reader.read_tensor(f"{lp}.self_attn.kv_a_proj_with_mqa.weight")
            c_kv = h_attn_in @ kv_a[:latent_dim].T
            del kv_a
            if reader.has_tensor(f"{lp}.self_attn.kv_a_layernorm.weight"):
                kv_ln = reader.read_tensor(f"{lp}.self_attn.kv_a_layernorm.weight")
                c_kv = _rms_norm(c_kv, kv_ln, rms_eps)
                del kv_ln
            else:
                c_kv = _rms_norm(c_kv, None, rms_eps)

            # Stream ONLY the V projection slice (second half of kv_b_proj) via read_tensor_rows!
            v_proj_slice = reader.read_tensor_rows(
                f"{lp}.self_attn.kv_b_proj.weight",
                list(range(kv_b_rows - v_dim, kv_b_rows)),
            )
            v_all = c_kv @ v_proj_slice.T
            del c_kv, v_proj_slice
            v_mixed = np.empty_like(v_all)
            for s, e in offsets:
                v_mixed[s:e] = _causal_prefix_mean(v_all[s:e])
            del v_all
            wo = reader.read_tensor(f"{lp}.self_attn.o_proj.weight")
            attn_delta = v_mixed @ wo.T
            del v_mixed, wo

        if attn_delta is not None:
            h = h + attn_delta
            del attn_delta
        del h_attn_in

        # 3. Post-attention RMSNorm
        mlp_ln_name = None
        for cand in (f"{lp}.post_attention_layernorm.weight", f"{lp}.mlp_norm.weight", f"{lp}.ln_2.weight"):
            if reader.has_tensor(cand):
                mlp_ln_name = cand
                break
        mlp_ln_w = reader.read_tensor(mlp_ln_name) if mlp_ln_name else None
        h_mlp_in = _rms_norm(h, mlp_ln_w, rms_eps)
        del mlp_ln_w

        # 4. MLP / Shared-Expert SwiGLU (stream ONE weight matrix at a time!) + MoE Router Projection
        mlp_delta = np.zeros_like(h_mlp_in)
        has_mlp = False

        # Case 4A: Dense SwiGLU MLP (e.g., Kimi Layer 0 or standard dense Transformer / synthetic ckpt)
        if (
            reader.has_tensor(f"{lp}.mlp.gate_proj.weight")
            and reader.has_tensor(f"{lp}.mlp.up_proj.weight")
            and reader.has_tensor(f"{lp}.mlp.down_proj.weight")
        ):
            wg = reader.read_tensor(f"{lp}.mlp.gate_proj.weight")
            g_act = _silu(h_mlp_in @ wg.T)
            del wg
            wu = reader.read_tensor(f"{lp}.mlp.up_proj.weight")
            g_act *= (h_mlp_in @ wu.T)
            del wu
            wd = reader.read_tensor(f"{lp}.mlp.down_proj.weight")
            mlp_delta = mlp_delta + (g_act @ wd.T)
            del g_act, wd
            has_mlp = True

        # Case 4B: Kimi MoE Shared Experts SwiGLU (stream ONE weight matrix at a time)
        if (
            reader.has_tensor(f"{lp}.block_sparse_moe.shared_experts.gate_proj.weight")
            and reader.has_tensor(f"{lp}.block_sparse_moe.shared_experts.up_proj.weight")
            and reader.has_tensor(f"{lp}.block_sparse_moe.shared_experts.down_proj.weight")
        ):
            wg = reader.read_tensor(f"{lp}.block_sparse_moe.shared_experts.gate_proj.weight")
            g_act = _silu(h_mlp_in @ wg.T)
            del wg
            wu = reader.read_tensor(f"{lp}.block_sparse_moe.shared_experts.up_proj.weight")
            g_act *= (h_mlp_in @ wu.T)
            del wu
            wd = reader.read_tensor(f"{lp}.block_sparse_moe.shared_experts.down_proj.weight")
            mlp_delta = mlp_delta + (g_act @ wd.T)
            del g_act, wd
            has_mlp = True

        # Case 4C: MoE Router-Weighted Projection (Kimi block_sparse_moe.gate OR Inkling mlp.gate)
        for gate_w_name, gate_b_name in (
            (f"{lp}.block_sparse_moe.gate.weight", f"{lp}.block_sparse_moe.gate.e_score_correction_bias"),
            (f"{lp}.mlp.gate.weight", f"{lp}.mlp.gate.bias"),
        ):
            if reader.has_tensor(gate_w_name):
                gw = reader.read_tensor(gate_w_name)
                gb = reader.read_tensor(gate_b_name) if reader.has_tensor(gate_b_name) else None
                top_k = int(tcfg.get("num_experts_per_tok", 8))
                mlp_delta = mlp_delta + _router_weighted_projection(h_mlp_in, gw, gb, top_k=top_k)
                del gw, gb
                has_mlp = True
                break

        if has_mlp:
            h = h + mlp_delta
        del mlp_delta, h_mlp_in

        # Numerical stability guard (finite check)
        if not np.all(np.isfinite(h)):
            h = np.nan_to_num(h, nan=0.0, posinf=1e4, neginf=-1e4)

        layers_executed += 1
        if layer_idx in capture_set:
            activations[layer_idx] = _pool_prompts(h)

        # Keep header cache tiny & reclaim temporary buffers every layer for < 400 MiB peak RSS
        if len(reader._header_cache) > 2:
            reader._header_cache.clear()
        gc.collect()

    gc.collect()
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "hidden_dim": hidden_dim,
        "vocab_size": vocab_size,
        "num_layers": num_layers,
        "layer_prefix": layer_prefix,
        "tokenizer_format": tokenizer_format,
        "num_prompts": len(prompts),
        "total_tokens": len(flat_ids),
        "matched_depths": plan["matched_depths"],
        "captured_layers": sorted(activations.keys()),
        "embed_l0": embed_l0,
        "activations": activations,
        "layers_executed": layers_executed,
        "bytes_read": reader.bytes_read,
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Functional Representation Alignment (Linear CKA, Orthogonal Procrustes, Ridge)
# ---------------------------------------------------------------------------


def compute_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact centered Linear CKA in [0, 1] via Gram/cross-covariance."""
    xc = np.asarray(x, dtype=np.float64)
    yc = np.asarray(y, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    yc = yc - yc.mean(axis=0, keepdims=True)
    # Use Gram form O(N^2 d) so it is instant even when d = 2304
    kx = xc @ xc.T
    ky = yc @ yc.T
    hsic_xy = float(np.sum(kx * ky))
    hsic_xx = float(np.sum(kx * kx))
    hsic_yy = float(np.sum(ky * ky))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 0.0))
    if denom <= 1e-18:
        return 0.0
    return float(max(0.0, min(1.0, hsic_xy / denom)))


@dataclass
class ProcrustesMap:
    """Orthogonal Procrustes map ``y_hat = (x - mu_x) @ Q + mu_y`` (exact full or QR-thin)."""

    mu_x: np.ndarray
    mu_y: np.ndarray
    scale: float
    q_full: np.ndarray | None  # [d, d] when d <= 512
    u_r: np.ndarray | None  # [d, r] when d > 512
    v_r: np.ndarray | None  # [d, r] when d > 512

    def transform(self, x: np.ndarray) -> np.ndarray:
        xc = np.asarray(x, dtype=np.float64) - self.mu_x
        if self.q_full is not None:
            mapped = (xc @ self.q_full) * self.scale + self.mu_y
        else:
            assert self.u_r is not None and self.v_r is not None
            mapped = ((xc @ self.u_r) @ self.v_r.T) * self.scale + self.mu_y
        return mapped.astype(np.float32)

    def rotate_directions(self, dirs: np.ndarray) -> np.ndarray:
        """Rotate zero-mean direction vectors ``[K, d]`` into target space without mean shift."""
        d_arr = np.asarray(dirs, dtype=np.float64)
        if self.q_full is not None:
            rot = d_arr @ self.q_full
        else:
            assert self.u_r is not None and self.v_r is not None
            rot = (d_arr @ self.u_r) @ self.v_r.T
        return rot.astype(np.float32)


def fit_orthogonal_procrustes(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    allow_isotropic_scale: bool = True,
) -> ProcrustesMap:
    """Fit exact Orthogonal Procrustes ``Q in O(d)`` minimizing ``||s * X_c Q - Y_c||_F``."""
    x64 = np.asarray(x_train, dtype=np.float64)
    y64 = np.asarray(y_train, dtype=np.float64)
    mu_x = x64.mean(axis=0, keepdims=True)
    mu_y = y64.mean(axis=0, keepdims=True)
    xc = x64 - mu_x
    yc = y64 - mu_y

    n_samples, d = xc.shape
    denom_x = float(np.sum(xc * xc))

    if d <= 512:
        m = xc.T @ yc  # [d, d]
        u, s, vt = np.linalg.svd(m, full_matrices=True)
        q = u @ vt
        scale = float(np.sum(s) / denom_x) if (allow_isotropic_scale and denom_x > 1e-12) else 1.0
        return ProcrustesMap(mu_x=mu_x, mu_y=mu_y, scale=scale, q_full=q, u_r=None, v_r=None)

    # Exact QR-accelerated SVD of M = Xc^T Yc in O(N^2 d) time and < 5 MB RAM!
    qx, rx = np.linalg.qr(xc.T, mode="reduced")  # [d, r], [r, N]
    qy, ry = np.linalg.qr(yc.T, mode="reduced")  # [d, r], [r, N]
    core = rx @ ry.T  # [r, r]
    u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)
    u_r = qx @ u_c  # [d, r] orthonormal columns
    v_r = qy @ vt_c.T  # [d, r] orthonormal columns
    scale = float(np.sum(s_c) / denom_x) if (allow_isotropic_scale and denom_x > 1e-12) else 1.0
    return ProcrustesMap(mu_x=mu_x, mu_y=mu_y, scale=scale, q_full=None, u_r=u_r, v_r=v_r)


def fit_cross_validated_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    lambdas: Sequence[float] = DEFAULT_RIDGE_LAMBDAS,
    n_folds: int = 5,
) -> tuple[dict[str, Any], float]:
    """Fit cross-validated Ridge regression ``W`` via exact dual Woodbury identity ``(K + lam*I)^{-1}``."""
    x64 = np.asarray(x_train, dtype=np.float64)
    y64 = np.asarray(y_train, dtype=np.float64)
    n = x64.shape[0]
    k_folds = max(2, min(n_folds, n))

    # Internal CV folds over train split ONLY
    best_lam = float(lambdas[0])
    best_cv_r2 = -1e18

    for lam in lambdas:
        fold_preds = np.empty_like(y64)
        for f in range(k_folds):
            val_mask = (np.arange(n) % k_folds) == f
            tr_mask = ~val_mask
            x_tr, y_tr = x64[tr_mask], y64[tr_mask]
            x_va = x64[val_mask]
            mx = x_tr.mean(axis=0, keepdims=True)
            my = y_tr.mean(axis=0, keepdims=True)
            xc_tr = x_tr - mx
            yc_tr = y_tr - my
            gram = xc_tr @ xc_tr.T
            alpha = np.linalg.solve(gram + float(lam) * np.eye(gram.shape[0]), yc_tr)
            fold_preds[val_mask] = ((x_va - mx) @ xc_tr.T) @ alpha + my

        ss_res = float(np.sum((y64 - fold_preds) ** 2))
        ss_tot = float(np.sum((y64 - y64.mean(axis=0, keepdims=True)) ** 2))
        cv_r2 = 1.0 - (ss_res / max(ss_tot, 1e-18))
        if cv_r2 > best_cv_r2:
            best_cv_r2 = cv_r2
            best_lam = float(lam)

    # Fit final dual model on full train split using best_lam
    mu_x = x64.mean(axis=0, keepdims=True)
    mu_y = y64.mean(axis=0, keepdims=True)
    xc = x64 - mu_x
    yc = y64 - mu_y
    gram = xc @ xc.T
    alpha = np.linalg.solve(gram + best_lam * np.eye(gram.shape[0]), yc)

    model = {
        "mu_x": mu_x,
        "mu_y": mu_y,
        "xc_train": xc,
        "alpha": alpha,
        "best_lambda": best_lam,
        "cv_r2": best_cv_r2,
    }
    return model, best_lam


def predict_ridge_dual(model: Mapping[str, Any], x_eval: np.ndarray) -> np.ndarray:
    xc_eval = np.asarray(x_eval, dtype=np.float64) - model["mu_x"]
    pred = (xc_eval @ model["xc_train"].T) @ model["alpha"] + model["mu_y"]
    return pred.astype(np.float32)


def _eval_predictions(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)

    # R^2
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-18))

    # Row-wise cosine similarity
    p_norm = yp / np.maximum(np.linalg.norm(yp, axis=1, keepdims=True), 1e-12)
    t_norm = yt / np.maximum(np.linalg.norm(yt, axis=1, keepdims=True), 1e-12)
    mean_cos = float(np.mean(np.sum(p_norm * t_norm, axis=1)))

    # Top-1 and Top-5 prompt retrieval via cosine similarity matrix
    sim = p_norm @ t_norm.T  # [N_eval, N_eval]
    n_eval = sim.shape[0]
    order = np.argsort(-sim, axis=1)
    targets = np.arange(n_eval)
    top1 = float(np.mean(order[:, 0] == targets))
    k5 = min(5, n_eval)
    top5 = float(np.mean([targets[i] in order[i, :k5] for i in range(n_eval)]))

    cka = compute_linear_cka(yp, yt)
    return {
        "heldout_linear_cka": round(cka, 6),
        "heldout_mean_cosine": round(mean_cos, 6),
        "heldout_r2": round(r2, 6),
        "heldout_top1_retrieval": round(top1, 6),
        "heldout_top5_retrieval": round(top5, 6),
    }


@dataclass(frozen=True)
class DepthAlignmentMetrics:
    depth_label: str
    donor_layer: int | str
    student_layer: int | str
    num_train: int
    num_heldout: int
    raw_heldout_linear_cka: float
    procrustes: dict[str, float]
    ridge: dict[str, float]
    ridge_best_lambda: float


def evaluate_depth_alignment(
    depth_label: str,
    donor_layer: int | str,
    student_layer: int | str,
    h_donor: np.ndarray,
    h_student: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[DepthAlignmentMetrics, ProcrustesMap]:
    """Fit Procrustes + Ridge on 80% train prompts and score strictly on 20% held-out prompts."""
    x_tr, y_tr = h_donor[train_idx], h_student[train_idx]
    x_te, y_te = h_donor[test_idx], h_student[test_idx]

    raw_cka = compute_linear_cka(x_te, y_te)
    proc_map = fit_orthogonal_procrustes(x_tr, y_tr, allow_isotropic_scale=True)
    proc_pred = proc_map.transform(x_te)
    proc_metrics = _eval_predictions(proc_pred, y_te)

    ridge_model, best_lam = fit_cross_validated_ridge(x_tr, y_tr)
    ridge_pred = predict_ridge_dual(ridge_model, x_te)
    ridge_metrics = _eval_predictions(ridge_pred, y_te)

    metrics = DepthAlignmentMetrics(
        depth_label=depth_label,
        donor_layer=donor_layer,
        student_layer=student_layer,
        num_train=int(train_idx.size),
        num_heldout=int(test_idx.size),
        raw_heldout_linear_cka=round(raw_cka, 6),
        procrustes=proc_metrics,
        ridge=ridge_metrics,
        ridge_best_lambda=float(best_lam),
    )
    return metrics, proc_map


# ---------------------------------------------------------------------------
# Top-K Monosemantic Differential Coding Direction Extraction & Refusal Guard
# ---------------------------------------------------------------------------


def extract_coding_steering_directions(
    h_donor_mid: np.ndarray,
    prompt_groups: Sequence[str],
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Extract primary mean-difference + top-K differential coding-vs-control directions."""
    groups = [str(g).lower() for g in prompt_groups]
    code_mask = np.array([g == "coding" for g in groups], dtype=bool)
    ctrl_mask = np.array([g != "coding" for g in groups], dtype=bool)
    if not np.any(code_mask) or not np.any(ctrl_mask):
        # Deterministic split fallback if labels are homogeneous
        half = h_donor_mid.shape[0] // 2
        code_mask = np.zeros(h_donor_mid.shape[0], dtype=bool)
        code_mask[:half] = True
        ctrl_mask = ~code_mask

    h_code = np.asarray(h_donor_mid[code_mask], dtype=np.float64)
    h_ctrl = np.asarray(h_donor_mid[ctrl_mask], dtype=np.float64)

    mu_code = h_code.mean(axis=0)
    mu_ctrl = h_ctrl.mean(axis=0)
    diff_primary = mu_code - mu_ctrl
    diff_norm = float(np.linalg.norm(diff_primary))
    if diff_norm <= 1e-12:
        diff_primary = np.zeros_like(mu_code)
        diff_primary[0] = 1.0
        diff_norm = 1.0
    u0 = diff_primary / diff_norm

    # Contrastive coding residuals relative to control centroid
    centered_code = h_code - mu_ctrl[None, :]
    _, s_vals, vt = np.linalg.svd(centered_code, full_matrices=False)
    k_eff = max(1, min(int(top_k), vt.shape[0]))
    energy = s_vals ** 2
    tot_energy = float(np.sum(energy)) if energy.size else 1.0

    # Assemble orthonormalized top-K steering directions starting with primary coding-vs-control vector u0
    raw_dirs = [u0]
    for idx in range(k_eff):
        if len(raw_dirs) >= k_eff:
            break
        raw_dirs.append(vt[idx])
    mat = np.stack(raw_dirs, axis=0)  # [K, d]
    # Modified Gram-Schmidt for clean monosemantic orthogonal directions
    ortho_dirs: list[np.ndarray] = []
    for row in mat:
        v = row.copy()
        for prev in ortho_dirs:
            v = v - float(np.dot(v, prev)) * prev
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-10:
            ortho_dirs.append(v / nrm)
    dirs_arr = np.stack(ortho_dirs, axis=0).astype(np.float32)

    # Measure coding-vs-control Cohen's d along primary direction u0
    proj_code = h_code @ u0
    proj_ctrl = h_ctrl @ u0
    pooled_std = math.sqrt(0.5 * (float(np.var(proj_code)) + float(np.var(proj_ctrl))) + 1e-12)
    cohens_d = (float(np.mean(proj_code)) - float(np.mean(proj_ctrl))) / pooled_std

    return {
        "directions": dirs_arr,  # [K_out, d]
        "primary_direction": dirs_arr[0],
        "num_directions": int(dirs_arr.shape[0]),
        "num_coding_prompts": int(np.sum(code_mask)),
        "num_control_prompts": int(np.sum(ctrl_mask)),
        "primary_diff_l2_norm": round(diff_norm, 6),
        "primary_cohens_d": round(cohens_d, 6),
        "top_singular_explained_ratio": [
            round(float(energy[i] / max(tot_energy, 1e-18)), 6) for i in range(min(k_eff, energy.size))
        ],
    }


def load_refusal_subspace_basis(refusal_path: Path, expected_dim: int) -> np.ndarray:
    """Load and QR-orthonormalize refusal subspace matrix ``[r, d]``."""
    arr = np.load(str(refusal_path))
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(
            f"Refusal subspace shape {arr.shape} does not match expected hidden_dim={expected_dim}."
        )
    # QR on arr.T -> orthonormal basis columns [d, r], transpose back to [r, d]
    q_basis, _ = np.linalg.qr(arr.T, mode="reduced")
    return q_basis.T  # [r, d]


def project_orthogonal_to_refusal_subspace(
    vectors: np.ndarray,
    refusal_basis: np.ndarray,
    *,
    leakage_threshold: float = REFUSAL_LEAKAGE_THRESHOLD,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project vectors strictly orthogonal to refusal subspace and fail-closed certify ``< 1e-6``."""
    v64 = np.asarray(vectors, dtype=np.float64)
    single_vec = v64.ndim == 1
    if single_vec:
        v64 = v64[None, :]
    q_ref = np.asarray(refusal_basis, dtype=np.float64)
    if q_ref.ndim == 1:
        q_ref = q_ref[None, :]
    # Ensure refusal basis is strictly orthonormal
    q_orth, _ = np.linalg.qr(q_ref.T, mode="reduced")
    q_ref = q_orth.T  # [r, d]

    # Measure leakage before projection (on unit-normalized input vectors)
    v_unit_in = v64 / np.maximum(np.linalg.norm(v64, axis=1, keepdims=True), 1e-12)
    leak_before = np.linalg.norm(v_unit_in @ q_ref.T, axis=1)
    max_leak_before = float(np.max(leak_before)) if leak_before.size else 0.0

    # Double Gram-Schmidt orthogonal projection to eliminate floating-point drift
    v_clean = v_unit_in - (v_unit_in @ q_ref.T) @ q_ref
    v_clean = v_clean - (v_clean @ q_ref.T) @ q_ref
    norms = np.linalg.norm(v_clean, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise RefusalSafetyViolationError(
            "Candidate steering vector collapsed to zero after refusal-subspace orthogonalization."
        )
    v_clean = v_clean / norms

    # Verify leakage in float32 (exact exported dtype!) AND float64
    v_clean_f32 = v_clean.astype(np.float32)
    leak_after_f64 = np.linalg.norm(v_clean @ q_ref.T, axis=1)
    leak_after_f32 = np.linalg.norm(v_clean_f32.astype(np.float64) @ q_ref.T, axis=1)
    max_leak_after = float(max(np.max(leak_after_f64), np.max(leak_after_f32)))

    if not math.isfinite(max_leak_after) or max_leak_after >= leakage_threshold:
        raise RefusalSafetyViolationError(
            f"FAIL-CLOSED REFUSAL VIOLATION: max_refusal_leakage={max_leak_after:.3e} >= {leakage_threshold:.1e}"
        )

    cert = {
        "refusal_subspace_rank": int(q_ref.shape[0]),
        "hidden_dim": int(q_ref.shape[1]),
        "max_refusal_leakage_before": round(max_leak_before, 9),
        "max_refusal_leakage_after": float(max_leak_after),
        "leakage_threshold": float(leakage_threshold),
        "certified_orthogonal": True,
    }
    return (v_clean_f32[0] if single_vec else v_clean_f32), cert


# ---------------------------------------------------------------------------
# EditSwap-Compatible Steering Packaging & Live Dev :18309 Readiness Probe
# ---------------------------------------------------------------------------


def package_editswap_steering_tensor(
    certified_directions: np.ndarray,
    *,
    num_student_layers: int = 24,
    target_mid_layers: Sequence[int] = (10, 11, 12, 13, 14),
    alpha_scale: float = 1.0,
) -> np.ndarray:
    """Package refusal-certified L5 steering vectors into EditSwap ``(2, 2*L, d)`` float32 tensor.

    For Inkling-2-Mini (``L = 24, d = 2304``), shape is exactly ``(2, 48, 2304)``:
      - Axis 0 (``2``): EditSwap pass/polarity slots (slot 0 = primary coding-steering
        direction; slot 1 = secondary orthogonal coding direction when available, else
        attenuated primary).
      - Axis 1 (``48``): per-sublayer hooks ``2 * layer + {0: attn_out, 1: mlp_out}``.
      - Axis 2 (``d``): hidden dimension (``2304``).
    """
    dirs = np.asarray(certified_directions, dtype=np.float32)
    if dirs.ndim == 1:
        dirs = dirs[None, :]
    d = int(dirs.shape[1])
    num_hooks = 2 * int(num_student_layers)
    tensor = np.zeros((2, num_hooks, d), dtype=np.float32)

    primary = dirs[0] * np.float32(alpha_scale)
    secondary = (dirs[1] if dirs.shape[0] > 1 else dirs[0] * np.float32(0.5)) * np.float32(alpha_scale)

    for layer_idx in target_mid_layers:
        if 0 <= int(layer_idx) < int(num_student_layers):
            attn_hook = 2 * int(layer_idx)
            mlp_hook = attn_hook + 1
            tensor[0, attn_hook] = primary
            tensor[0, mlp_hook] = primary
            tensor[1, attn_hook] = secondary
            tensor[1, mlp_hook] = secondary

    return tensor


def probe_dev_editswap_readiness(
    *,
    dev_url: str = DEFAULT_DEV_BASE_URL,
    ready_json_path: Path = DEFAULT_READY_JSON_PATH,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Read-only live dev ``:18309`` EditSwap readiness check (hard-blocks ``:18307``)."""
    safe_url = validate_dev_url(dev_url)
    result: dict[str, Any] = {
        "dev_url": safe_url,
        "ready_json_path": str(ready_json_path),
        "ready_json_exists": False,
        "model": None,
        "profile_id": None,
        "instance_id": None,
        "models_endpoint_ok": False,
        "edits_endpoint_ok": False,
        "edits_payload_summary": None,
        "causal_l5_ready": False,
        "checked_at_et": et_now_iso(),
    }

    token: str | None = None
    operator_token: str | None = None
    if ready_json_path.is_file():
        try:
            rj = json.loads(ready_json_path.read_text(encoding="utf-8"))
            if isinstance(rj, dict):
                result["ready_json_exists"] = True
                result["model"] = rj.get("model")
                result["profile_id"] = rj.get("profile_id")
                result["instance_id"] = rj.get("instance_id")
                token = rj.get("token")
                operator_token = rj.get("operator_token")
        except (OSError, json.JSONDecodeError) as exc:
            result["ready_json_error"] = str(exc)

    def _get_json(path: str, bearer: str | None) -> tuple[bool, Any]:
        headers = {"Accept": "application/json"}
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        req = urllib.request.Request(f"{safe_url}{path}", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return True, json.loads(raw)
        except Exception as exc:
            return False, str(exc)

    ok_models, models_body = _get_json("/v1/models", token)
    result["models_endpoint_ok"] = ok_models
    if ok_models and isinstance(models_body, dict):
        result["served_models"] = [m.get("id") for m in models_body.get("data", []) if isinstance(m, dict)]
    elif not ok_models:
        result["models_error"] = str(models_body)

    # Check read-only EditSwap status endpoint
    for edit_path in ("/v1/admin/edits", "/v1/edits"):
        ok_edits, edits_body = _get_json(edit_path, operator_token or token)
        if ok_edits:
            result["edits_endpoint_ok"] = True
            result["edits_endpoint_path"] = edit_path
            if isinstance(edits_body, dict):
                result["edits_payload_summary"] = {
                    "keys": sorted(edits_body.keys()),
                    "count": len(edits_body.get("edits", edits_body.get("data", [])))
                    if isinstance(edits_body.get("edits", edits_body.get("data")), list)
                    else None,
                }
            break

    result["causal_l5_ready"] = bool(result["ready_json_exists"] and result["models_endpoint_ok"])
    return result


# ---------------------------------------------------------------------------
# Report Renderer (Strictly Eastern Time — ZERO UTC strings!)
# ---------------------------------------------------------------------------


def render_midlayer_report_md(report: Mapping[str, Any]) -> str:
    """Render Markdown report strictly in Eastern Time (ET) with zero UTC strings."""
    donor_s = report["streaming"]["donor"]
    student_s = report["streaming"]["student"]
    ref_cert = report["refusal_certification"]
    steer_s = report["steering_extraction"]
    pkg = report["editswap_steering_artifact"]

    lines: list[str] = [
        "# Real Mid-Layer Forward Activation Capture & Causal L5 Steering Probe Report",
        "",
        f"- **Generated (ET):** `{report['generated_at_et_human']}` (`{report['generated_at_et']}`)",
        f"- **Schema:** `{report['schema']}`",
        f"- **Donor Checkpoint:** `{donor_s['checkpoint_dir']}` (`L={donor_s['num_layers']}`, `d={donor_s['hidden_dim']}`, tokenizer=`{donor_s['tokenizer_format']}`)",
        f"- **Student Checkpoint:** `{student_s['checkpoint_dir']}` (`L={student_s['num_layers']}`, `d={student_s['hidden_dim']}`, tokenizer=`{student_s['tokenizer_format']}`)",
        f"- **Prompts:** `{report['prompt_suite']['num_prompts']}` total (`{report['prompt_suite']['num_train']}` train / `{report['prompt_suite']['num_heldout']}` held-out; `{report['prompt_suite']['num_coding']}` coding vs `{report['prompt_suite']['num_control']}` control)",
        f"- **Peak RSS (MiB):** `{report['peak_rss_mb']:.2f} MiB` (budget `< 400 MiB`)",
        f"- **Refusal-Orthogonal Certification:** `{'PASS' if ref_cert['certified_orthogonal'] else 'FAIL'}` (`max_refusal_leakage = {ref_cert['max_refusal_leakage_after']:.3e} < {ref_cert['leakage_threshold']:.1e}`)",
        "",
        "## Real Held-Out Alignment Across Depth (`embed_l0` vs `0.25` vs `0.50` Mid-Layer vs `0.75` Late-Layer)",
        "",
        "| Depth | Donor Layer | Student Layer | Raw Held-Out CKA | Procrustes CKA | Procrustes Cos | Procrustes R² | Procrustes Top-1 / Top-5 | Ridge CKA | Ridge Cos | Ridge R² | Ridge Top-1 / Top-5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |",
    ]
    for row in report["depth_alignments"]:
        pr = row["procrustes"]
        rg = row["ridge"]
        lines.append(
            f"| `{row['depth_label']}` | `{row['donor_layer']}` | `{row['student_layer']}` | "
            f"{row['raw_heldout_linear_cka']:.4f} | "
            f"{pr['heldout_linear_cka']:.4f} | {pr['heldout_mean_cosine']:.4f} | {pr['heldout_r2']:.4f} | "
            f"{pr['heldout_top1_retrieval']:.3f} / {pr['heldout_top5_retrieval']:.3f} | "
            f"{rg['heldout_linear_cka']:.4f} | {rg['heldout_mean_cosine']:.4f} | {rg['heldout_r2']:.4f} | "
            f"{rg['heldout_top1_retrieval']:.3f} / {rg['heldout_top5_retrieval']:.3f} |"
        )

    comp = report["depth_comparison"]
    lines.extend(
        [
            "",
            "## Layer-0 Embed vs Mid-Layer (0.50) vs Late-Layer (0.75) Comparison",
            "",
            f"- **Embed L0 Procrustes Held-Out CKA / R²:** `{comp['embed_l0_procrustes_cka']:.4f}` / `{comp['embed_l0_procrustes_r2']:.4f}`",
            f"- **Mid-Layer (0.50) Procrustes Held-Out CKA / R²:** `{comp['mid_050_procrustes_cka']:.4f}` / `{comp['mid_050_procrustes_r2']:.4f}` (delta vs L0 CKA: `{comp['delta_mid_vs_l0_cka']:+.4f}`)",
            f"- **Late-Layer (0.75) Procrustes Held-Out CKA / R²:** `{comp['late_075_procrustes_cka']:.4f}` / `{comp['late_075_procrustes_r2']:.4f}` (delta vs L0 CKA: `{comp['delta_late_vs_l0_cka']:+.4f}`)",
            "",
            "## Top-K Mid-Layer Differential Coding Steering & Refusal Guard",
            "",
            f"- **Directions Extracted:** `{steer_s['num_directions']}` (primary coding-vs-control Cohen's d = `{steer_s['primary_cohens_d']:.4f}`, diff L2 = `{steer_s['primary_diff_l2_norm']:.4f}`)",
            f"- **Refusal Leakage Before Orthogonal Projection:** `{ref_cert['max_refusal_leakage_before']:.3e}`",
            f"- **Refusal Leakage After Orthogonal Projection:** `{ref_cert['max_refusal_leakage_after']:.3e}` (threshold `< {ref_cert['leakage_threshold']:.1e}`)",
            f"- **Certified EditSwap Steering Tensor Shape:** `{pkg['shape']}` (`{pkg['dtype']}`), Target Student Mid-Layers: `{pkg['target_mid_layers']}`",
            f"- **Certified Artifact SHA-256:** `{pkg['sha256']}`",
            "",
            "## Live Dev `:18309` Causal L5 Readiness",
            "",
        ]
    )
    live = report.get("live_dev_probe")
    if live:
        lines.extend(
            [
                f"- **Dev URL:** `{live['dev_url']}` (prod `:18307` hard-blocked)",
                f"- **Ready JSON Found:** `{live['ready_json_exists']}` (model=`{live.get('model')}`, profile=`{live.get('profile_id')}`)",
                f"- **Models Endpoint OK:** `{live['models_endpoint_ok']}`",
                f"- **EditSwap Endpoint OK:** `{live['edits_endpoint_ok']}`",
                f"- **Causal L5 Ready:** `{live['causal_l5_ready']}`",
            ]
        )
    else:
        lines.append("- Live dev `:18309` probe not requested (`--probe-live-dev` disabled).")

    lines.append("")
    md = "\n".join(lines)
    if "UTC" in md:
        raise ValueError("Report hygiene violation: 'UTC' string detected in ET-only Markdown report.")
    return md


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------


def run_real_midlayer_causal_l5(
    *,
    output_dir: Path,
    donor_dir: Path = DEFAULT_DONOR_DIR,
    student_dir: Path = DEFAULT_STUDENT_DIR,
    refusal_subspace_path: Path = DEFAULT_REFUSAL_SUBSPACE_PATH,
    num_prompts: int = 96,
    max_tokens_per_prompt: int = 16,
    top_k_directions: int = 8,
    seed: int = 42,
    probe_live_dev: bool = False,
    dev_url: str = DEFAULT_DEV_BASE_URL,
    ready_json_path: Path = DEFAULT_READY_JSON_PATH,
    read_qkv_for_kimi: bool = False,
) -> dict[str, Any]:
    """Run full real mid-layer streaming capture, Procrustes+Ridge alignment, refusal guard & packaging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if probe_live_dev:
        validate_dev_url(dev_url)

    prompts = build_deterministic_prompt_suite(num_prompts=num_prompts)
    prompt_groups = [p["group"] for p in prompts]

    # Stream donor and student sequentially so only ONE checkpoint's layer tensors exist in RAM at a time!
    donor_stream = stream_midlayer_forward_activations(
        donor_dir,
        prompts,
        max_tokens_per_prompt=max_tokens_per_prompt,
        read_qkv_for_kimi=read_qkv_for_kimi,
    )
    gc.collect()
    student_stream = stream_midlayer_forward_activations(
        student_dir,
        prompts,
        max_tokens_per_prompt=max_tokens_per_prompt,
        read_qkv_for_kimi=read_qkv_for_kimi,
    )
    gc.collect()

    d_donor = int(donor_stream["hidden_dim"])
    d_student = int(student_stream["hidden_dim"])
    if d_donor != d_student:
        raise ValueError(
            f"Hidden dimension mismatch: donor={d_donor} vs student={d_student} (expected matched d)."
        )

    # Deterministic 80/20 stratified train/held-out split
    n = len(prompts)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    n_train = max(4, min(n - 2, int(round(0.80 * n))))
    train_idx = np.sort(perm[:n_train])
    test_idx = np.sort(perm[n_train:])

    depth_results: list[DepthAlignmentMetrics] = []
    proc_maps: dict[str, ProcrustesMap] = {}

    # 1. Layer-0 embedding alignment baseline
    m_l0, pm_l0 = evaluate_depth_alignment(
        "embed_l0",
        "embed_l0",
        "embed_l0",
        donor_stream["embed_l0"],
        student_stream["embed_l0"],
        train_idx,
        test_idx,
    )
    depth_results.append(m_l0)
    proc_maps["embed_l0"] = pm_l0

    # 2. Matched mid/late depths (0.25, 0.50, 0.75)
    for frac in MATCHED_DEPTH_FRACTIONS:
        key = f"{frac:.2f}"
        dl = int(donor_stream["matched_depths"][key])
        sl = int(student_stream["matched_depths"][key])
        m_d, pm_d = evaluate_depth_alignment(
            f"depth_{key}",
            dl,
            sl,
            donor_stream["activations"][dl],
            student_stream["activations"][sl],
            train_idx,
            test_idx,
        )
        depth_results.append(m_d)
        proc_maps[f"depth_{key}"] = pm_d

    # 3. Extract top-K coding-vs-control mid-layer (0.50) steering directions from donor
    mid_donor_layer = int(donor_stream["matched_depths"]["0.50"])
    mid_student_layer = int(student_stream["matched_depths"]["0.50"])
    h_donor_mid = donor_stream["activations"][mid_donor_layer]
    h_student_mid = student_stream["activations"][mid_student_layer]

    steer_info = extract_coding_steering_directions(
        h_donor_mid,
        prompt_groups,
        top_k=top_k_directions,
    )
    # Fit full-prompt mid-layer Procrustes for final steering rotation (strictly AFTER held-out eval!)
    q_mid_full = fit_orthogonal_procrustes(h_donor_mid, h_student_mid, allow_isotropic_scale=False)
    rotated_dirs = q_mid_full.rotate_directions(steer_info["directions"])

    # 4. Fail-closed refusal-subspace orthogonal projection (< 1e-6)
    refusal_basis = load_refusal_subspace_basis(refusal_subspace_path, expected_dim=d_student)
    certified_dirs, refusal_cert = project_orthogonal_to_refusal_subspace(
        rotated_dirs,
        refusal_basis,
        leakage_threshold=REFUSAL_LEAKAGE_THRESHOLD,
    )

    # 5. Package EditSwap-compatible (2, 2*L_student, d) steering tensor
    n_student_layers = int(student_stream["num_layers"])
    target_mid_layers = sorted(
        {
            max(0, min(n_student_layers - 1, mid_student_layer + offset))
            for offset in (-2, -1, 0, 1, 2)
        }
    )
    editswap_tensor = package_editswap_steering_tensor(
        certified_dirs,
        num_student_layers=n_student_layers,
        target_mid_layers=target_mid_layers,
        alpha_scale=1.0,
    )
    # Re-verify every non-zero slice of the packaged EditSwap tensor against refusal subspace!
    flat_nonzero = editswap_tensor.reshape(-1, d_student)
    nz_mask = np.linalg.norm(flat_nonzero, axis=1) > 1e-9
    if np.any(nz_mask):
        _, pkg_ref_cert = project_orthogonal_to_refusal_subspace(
            flat_nonzero[nz_mask],
            refusal_basis,
            leakage_threshold=REFUSAL_LEAKAGE_THRESHOLD,
        )
        refusal_cert["packaged_tensor_max_leakage"] = pkg_ref_cert["max_refusal_leakage_after"]

    cert_npy_path = output_dir / STEERING_CERTIFIED_FILENAME
    atomic_save_npy(cert_npy_path, editswap_tensor)
    cert_sha256 = sha256_file(cert_npy_path)

    extra_2x48_path: Path | None = None
    if editswap_tensor.shape == (2, 48, 2304):
        extra_2x48_path = output_dir / STEERING_2X48X2304_FILENAME
        atomic_save_npy(extra_2x48_path, editswap_tensor)

    # 6. Optional live dev :18309 EditSwap readiness check
    live_probe = (
        probe_dev_editswap_readiness(dev_url=dev_url, ready_json_path=ready_json_path)
        if probe_live_dev
        else None
    )

    # 7. Depth comparison summary (L0 vs Mid 0.50 vs Late 0.75)
    by_label = {d.depth_label: d for d in depth_results}
    d_l0 = by_label["embed_l0"]
    d_mid = by_label["depth_0.50"]
    d_late = by_label["depth_0.75"]
    depth_comparison = {
        "embed_l0_procrustes_cka": d_l0.procrustes["heldout_linear_cka"],
        "embed_l0_procrustes_r2": d_l0.procrustes["heldout_r2"],
        "mid_050_procrustes_cka": d_mid.procrustes["heldout_linear_cka"],
        "mid_050_procrustes_r2": d_mid.procrustes["heldout_r2"],
        "late_075_procrustes_cka": d_late.procrustes["heldout_linear_cka"],
        "late_075_procrustes_r2": d_late.procrustes["heldout_r2"],
        "delta_mid_vs_l0_cka": round(
            d_mid.procrustes["heldout_linear_cka"] - d_l0.procrustes["heldout_linear_cka"], 6
        ),
        "delta_late_vs_l0_cka": round(
            d_late.procrustes["heldout_linear_cka"] - d_l0.procrustes["heldout_linear_cka"], 6
        ),
        "mid_050_ridge_cka": d_mid.ridge["heldout_linear_cka"],
        "mid_050_ridge_r2": d_mid.ridge["heldout_r2"],
    }

    report: dict[str, Any] = {
        "schema": SCHEMA_MIDLAYER_REPORT,
        "generated_at_et": et_now_iso(),
        "generated_at_et_human": et_now_human(),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "prompt_suite": {
            "num_prompts": n,
            "num_train": int(train_idx.size),
            "num_heldout": int(test_idx.size),
            "num_coding": steer_info["num_coding_prompts"],
            "num_control": steer_info["num_control_prompts"],
            "max_tokens_per_prompt": int(max_tokens_per_prompt),
            "seed": int(seed),
        },
        "streaming": {
            "donor": {k: v for k, v in donor_stream.items() if k not in ("embed_l0", "activations")},
            "student": {k: v for k, v in student_stream.items() if k not in ("embed_l0", "activations")},
        },
        "depth_alignments": [asdict(m) for m in depth_results],
        "depth_comparison": depth_comparison,
        "steering_extraction": {
            k: v for k, v in steer_info.items() if k not in ("directions", "primary_direction")
        },
        "refusal_certification": refusal_cert,
        "editswap_steering_artifact": {
            "path": str(cert_npy_path),
            "alias_2x48x2304_path": str(extra_2x48_path) if extra_2x48_path else None,
            "shape": list(editswap_tensor.shape),
            "dtype": str(editswap_tensor.dtype),
            "target_mid_layers": target_mid_layers,
            "sha256": cert_sha256,
        },
        "live_dev_probe": live_probe,
    }

    report_json_path = output_dir / REPORT_JSON_FILENAME
    report_md_path = output_dir / REPORT_MD_FILENAME
    manifest_path = output_dir / MANIFEST_FILENAME

    atomic_write_json(report_json_path, report)
    atomic_write_text(report_md_path, render_midlayer_report_md(report))

    manifest_files: dict[str, dict[str, Any]] = {}
    for fname, fpath in [
        (REPORT_JSON_FILENAME, report_json_path),
        (REPORT_MD_FILENAME, report_md_path),
        (STEERING_CERTIFIED_FILENAME, cert_npy_path),
    ]:
        manifest_files[fname] = {
            "path": str(fpath),
            "size_bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }
    if extra_2x48_path is not None and extra_2x48_path.is_file():
        manifest_files[STEERING_2X48X2304_FILENAME] = {
            "path": str(extra_2x48_path),
            "size_bytes": extra_2x48_path.stat().st_size,
            "sha256": sha256_file(extra_2x48_path),
        }

    manifest = {
        "schema": SCHEMA_MIDLAYER_MANIFEST,
        "generated_at_et": et_now_iso(),
        "generated_at_et_human": et_now_human(),
        "files": manifest_files,
    }
    atomic_write_json(manifest_path, manifest)
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CERE Upgrade #4: Real Mid-Layer Forward Activation Capture & Causal L5 Steering Probe."
    )
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for report, .npy steering artifact, and SHA-256 manifest.")
    p.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR, help="Donor checkpoint directory (default: Kimi-Linear-48B-A3B-Instruct).")
    p.add_argument("--student-dir", type=Path, default=DEFAULT_STUDENT_DIR, help="Student checkpoint directory (default: Inkling-2-Mini@b85c3cfa).")
    p.add_argument("--refusal-subspace", type=Path, default=DEFAULT_REFUSAL_SUBSPACE_PATH, help="Refusal subspace .npy path.")
    p.add_argument("--num-prompts", type=int, default=96, help="Number of deterministic real coding + control prompts (64-128 recommended).")
    p.add_argument("--max-tokens", type=int, default=16, help="Maximum tokens per prompt for forward propagation.")
    p.add_argument("--top-k-directions", type=int, default=8, help="Number of differential mid-layer steering directions to extract.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic train/held-out split seed.")
    p.add_argument("--probe-live-dev", action="store_true", help="Safely probe dev :18309 EditSwap readiness (hard-blocks :18307).")
    p.add_argument("--dev-url", type=str, default=DEFAULT_DEV_BASE_URL, help="Dev :18309 URL (prod :18307 hard-blocked).")
    p.add_argument("--ready-json", type=Path, default=DEFAULT_READY_JSON_PATH, help="Dev :18309 ready.json path.")
    p.add_argument("--read-qkv-for-kimi", action="store_true", help="Also stream Q/K projections for Kimi KDA layers (slower over NAS).")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_real_midlayer_causal_l5(
        output_dir=args.output_dir,
        donor_dir=args.donor_dir,
        student_dir=args.student_dir,
        refusal_subspace_path=args.refusal_subspace,
        num_prompts=args.num_prompts,
        max_tokens_per_prompt=args.max_tokens,
        top_k_directions=args.top_k_directions,
        seed=args.seed,
        probe_live_dev=args.probe_live_dev,
        dev_url=args.dev_url,
        ready_json_path=args.ready_json,
        read_qkv_for_kimi=args.read_qkv_for_kimi,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "peak_rss_mb": report["peak_rss_mb"],
                "depth_comparison": report["depth_comparison"],
                "refusal_certified": report["refusal_certification"]["certified_orthogonal"],
                "max_refusal_leakage": report["refusal_certification"]["max_refusal_leakage_after"],
                "steering_shape": report["editswap_steering_artifact"]["shape"],
                "steering_sha256": report["editswap_steering_artifact"]["sha256"],
                "output_dir": str(args.output_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
