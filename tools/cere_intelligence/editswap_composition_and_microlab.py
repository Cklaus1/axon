#!/usr/bin/env python3
"""RSI Research Upgrades #5 & #6 for CERE Intelligence.

1. **Upgrade #5 — Live EditSwap Multi-Asset Composition, Subspace Interference
   & Leave-One-Out / Shapley Pruning Engine** (``EditSwapCompositionPruner``):
   - Pure-Python streaming ``.safetensors`` loader (zero PyTorch dependency)
     supporting LoRA adapters (``lora_A`` / ``lora_B``), per-visit EditSwap
     steering tensors (``editswap.per_visit.dirs``), and arbitrary delta
     matrices across ``F32`` / ``F16`` / ``BF16`` / ``F64``.
   - Exact pairwise subspace interference matrix: Frobenius overlap
     (matching ``cere.math.adapter_interference/v1``), principal angles
     (``max_principal_cosine`` and ``cos(theta_max)``), Grassmannian chordal
     distance, norm-ratio interference, and optional live ``cere-math dynamics``
     anchoring.
   - Exact Leave-One-Out (``Delta_i^LOO = score(S) - score(S \\ {i})``) and
     exact Shapley marginal attribution (for ``|S| <= 8``) classifying every
     asset into ``KEEP``, ``CONSOLIDATE``, or ``PRUNE``, with an optional
     fail-closed live dev ``:18309`` EditSwap stack verifier that strictly
     hard-blocks prod GPU 1 (``:18307``) and guarantees
     ``POST /v1/cere/edits/reset`` in a ``finally:`` block.
   - Rank-bounded SVD subspace consolidation projected strictly orthogonal to
     the refusal subspace (``max_refusal_leakage < 1e-6``) with exact energy
     retention and compression ratios.

2. **Upgrade #6 — Empirical Micro-Lab Architecture & Init-Law Verifier**
   (``CereMicroLabRunner``):
   - Deterministic, pure-NumPy Micro-Transformer Lab with exact analytical
     backpropagation and AdamW optimization on a verifiable Multi-Hop
     Code-Symbol Induction & Bracket-Depth Benchmark.
   - Compares 4 frontier ``CERE-ARCH`` motifs under matched parameter budget:
       1. ``standard_fixed_mha``
       2. ``looped_shared_swa``
       3. ``gdn_gated_delta_net``
       4. ``kda_kimi_delta_attention``
     crossed with 2 initialization regimes:
       1. ``baseline_xavier``
       2. ``cere_opt_mined_depth_law`` (loading empirical depth-scaling slopes
          from ``<nas-dir>/fourth_wave/empirical_init_scaling_laws.json``).
   - Emits fail-closed ``PROMOTE_TO_CERE_ARCH_OPT`` vs ``REJECT`` verdicts,
     JSON artifacts, an Eastern-Time-only Markdown report (zero ``UTC``
     strings), and a SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_COMPOSITION_LOO_AUDIT = "cere.rsi.editswap_composition_loo_audit/v1"
SCHEMA_ADAPTER_INTERFERENCE = "cere.math.adapter_interference/v1"
SCHEMA_MICROLAB_ABLATION = "cere.rsi.microlab_arch_init_ablation/v1"
SCHEMA_COMPOSITION_MICROLAB_MANIFEST = "cere.rsi.composition_microlab_manifest/v1"

DEFAULT_NAS_DIR = Path(
    os.environ.get("CERE_NAS_DIR", "/mnt/nas/Models/hf-research")
)
DEFAULT_REFUSAL_SUBSPACE_PATH = Path(
    os.environ.get(
        "CERE_REFUSAL_SUBSPACE",
        "/var/lib/axon-forge/telemetry/inkling_refusal_subspace_2x2304.npy",
    )
)
DEFAULT_CERE_MATH_BIN = Path(
    os.environ.get(
        "CERE_MATH_BIN",
        "/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math",
    )
)
DEFAULT_MODEL_DESCRIPTOR = Path(
    os.environ.get(
        "CERE_MODEL_DESCRIPTOR",
        "/home/cklaus/projects/aicoding/cere/ai-cere/executor/models/inkling-2-mini.json",
    )
)
DEFAULT_ADAPTER_SEARCH_ROOTS: tuple[Path, ...] = (
    Path("/var/lib/axon-forge/editswap/active"),
    Path("/var/lib/axon-forge/cere-math-rsi-v3"),
)
DEFAULT_DEV_EDITSWAP_URL = "http://127.0.0.1:18309"
BLOCKED_PROD_PORTS: frozenset[int] = frozenset({18307})

REFUSAL_LEAKAGE_LIMIT = 1e-6
OVERLAP_KEEP_THRESHOLD = 0.35
OVERLAP_DESTRUCTIVE_THRESHOLD = 0.75

# Empirical defaults mined from 11 live NAS checkpoints (fourth_wave)
DEFAULT_MINED_INIT_SLOPES: dict[str, float] = {
    "attention_and_norms": -0.758477,
    "linear_recurrent_attention": -0.129381,
    "moe_router": -0.623232,
    "moe_router_and_shared_expert": -1.241229,
    "dense_mlp": 0.0,
}

MOTIF_NAMES: tuple[str, ...] = (
    "standard_fixed_mha",
    "looped_shared_swa",
    "gdn_gated_delta_net",
    "kda_kimi_delta_attention",
)
INIT_REGIMES: tuple[str, ...] = (
    "baseline_xavier",
    "cere_opt_mined_depth_law",
)


# ---------------------------------------------------------------------------
# Time, hashing, and atomic I/O helpers (Eastern Time only, zero UTC strings)
# ---------------------------------------------------------------------------


def et_now() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def et_now_iso() -> str:
    """Return current ISO-8601 timestamp with Eastern Time offset."""
    return et_now().isoformat()


def et_now_human() -> str:
    """Return human-readable Eastern Time string (e.g., ``2026-12-05 09:00:00 EST (ET)``)."""
    return et_now().strftime("%Y-%m-%d %H:%M:%S %Z (ET)")


def sha256_bytes(data: bytes) -> str:
    """Return ``sha256:<hex>`` digest for raw bytes."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return ``sha256:<hex>`` digest for a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def canonical_digest(obj: Any) -> str:
    """Deterministic SHA-256 digest of a JSON-serializable object."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256_bytes(raw)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write pretty-printed canonical JSON."""
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    atomic_write_text(path, text)


def _round6(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return round(float(val), 6)


# ---------------------------------------------------------------------------
# Pure-Python Streaming SafeTensors Reader & Writer (Zero PyTorch Required)
# ---------------------------------------------------------------------------

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[np.dtype[Any], int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
}


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], dict[str, str], int]:
    """Read only the JSON header of a ``.safetensors`` file without loading tensor bytes."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    raw_header = json.loads(header_bytes.decode("utf-8"))
    metadata = dict(raw_header.pop("__metadata__", {}))
    data_offset = 8 + header_len
    return raw_header, metadata, data_offset


def stream_safetensors_tensors(
    path: Path,
    tensor_names: Sequence[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Stream selected (or all) tensors from a ``.safetensors`` file as float32/float64 arrays."""
    header, metadata, data_offset = read_safetensors_header(path)
    wanted = list(header.keys()) if tensor_names is None else [k for k in tensor_names if k in header]
    tensors: dict[str, np.ndarray] = {}
    with path.open("rb") as fh:
        for name in wanted:
            info = header[name]
            dtype_str = str(info["dtype"])
            shape = tuple(int(dim) for dim in info["shape"])
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if dtype_str not in _SAFETENSORS_DTYPE_MAP:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name} in {path}")
            np_dtype, itemsize = _SAFETENSORS_DTYPE_MAP[dtype_str]
            expected_bytes = int(np.prod(shape)) * itemsize if shape else itemsize
            if end - start != expected_bytes:
                raise ValueError(
                    f"Byte size mismatch for {name} in {path}: offsets={end - start}, expected={expected_bytes}"
                )
            fh.seek(data_offset + start)
            buf = fh.read(end - start)
            arr = np.frombuffer(buf, dtype=np_dtype).reshape(shape)
            if dtype_str == "BF16":
                arr_f32 = (arr.astype(np.uint32) << 16).view(np.float32)
                tensors[name] = arr_f32.astype(np.float64, copy=False)
            elif dtype_str in ("F16", "F32"):
                tensors[name] = arr.astype(np.float64)
            else:
                tensors[name] = arr.astype(np.float64, copy=True)
    return tensors, metadata


def write_safetensors_f32(
    path: Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
) -> str:
    """Atomically write float32 tensors into a standard ``.safetensors`` file and return SHA-256."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return sha256_bytes(payload)


# ---------------------------------------------------------------------------
# Upgrade #5 — EditSwap Multi-Asset Composition, Interference & LOO Pruner
# ---------------------------------------------------------------------------


class ProdEndpointBlockedError(ValueError):
    """Raised immediately whenever any code attempts to touch prod GPU 1 (:18307)."""


def assert_non_prod_editswap_url(url: str) -> urllib.parse.ParseResult:
    """Fail-closed guard blocking prod GPU 1 (:18307) or prod-t4 endpoints."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ProdEndpointBlockedError(f"Unsupported EditSwap URL scheme: {url!r}")
    port = parsed.port
    if port in BLOCKED_PROD_PORTS or ":18307" in url or "prod-t4" in url.lower():
        raise ProdEndpointBlockedError(
            f"Hard-blocked prod GPU 1 EditSwap endpoint ({url!r}); port 18307 is strictly forbidden."
        )
    return parsed


@dataclass
class LoadedSubspaceAsset:
    """Subspace representation extracted from a real ``.safetensors`` LoRA or steering file."""

    asset_id: str
    asset_kind: str  # "lora_adapter" | "per_visit_steering" | "delta_tensor"
    source_path: str
    sha256: str
    ambient_dim: int
    effective_rank: int
    declared_rank: int
    frobenius_norm: float
    layers_touched: list[str]
    tensor_count: int
    intrinsic_score: float
    refusal_leakage: float
    basis_u: np.ndarray  # (ambient_dim, effective_rank) orthonormal columns
    singular_values: np.ndarray  # (effective_rank,) descending positive weights
    dominant_direction: np.ndarray  # (ambient_dim,) unit vector (signed dominant update)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "asset_kind": self.asset_kind,
            "source_path": self.source_path,
            "sha256": self.sha256,
            "ambient_dim": self.ambient_dim,
            "declared_rank": self.declared_rank,
            "effective_rank": self.effective_rank,
            "frobenius_norm": _round6(self.frobenius_norm),
            "layers_touched": list(self.layers_touched),
            "tensor_count": self.tensor_count,
            "intrinsic_score": _round6(self.intrinsic_score),
            "refusal_leakage": float(f"{self.refusal_leakage:.3e}"),
            "metadata": dict(self.metadata),
        }


def _orthonormalize_matrix(mat: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Compute thin SVD basis ``(U, S)`` with non-degenerate singular values."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.size == 0 or float(np.linalg.norm(arr)) <= tol:
        return np.zeros((arr.shape[0], 0), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    u, s, _ = np.linalg.svd(arr, full_matrices=False)
    cutoff = max(tol, float(s[0]) * 1e-9)
    keep = s > cutoff
    u = u[:, keep]
    s = s[keep]
    # Two-pass re-orthonormalization for tight numerical orthogonality
    if u.shape[1] > 0:
        q, r = np.linalg.qr(u, mode="reduced")
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        u = q * signs[None, :]
    return u, s


def load_refusal_subspace(
    path: Path | None,
    ambient_dim: int | None = None,
) -> tuple[np.ndarray, str]:
    """Load and orthonormalize refusal subspace ``Q_ref`` of shape ``(d, k)``."""
    if path is not None and path.exists():
        raw = np.asarray(np.load(path), dtype=np.float64)
        if raw.ndim == 1:
            raw = raw[None, :]
        # Convention: file is (k, d), e.g., (2, 2304). Transpose to columns (d, k).
        cols = raw.T if raw.shape[0] <= raw.shape[1] else raw
        if ambient_dim is not None and cols.shape[0] != ambient_dim:
            return np.zeros((ambient_dim, 0), dtype=np.float64), f"dim_mismatch:{cols.shape[0]}!={ambient_dim}"
        q, _ = _orthonormalize_matrix(cols)
        return q, str(path)
    if ambient_dim is not None:
        return np.zeros((ambient_dim, 0), dtype=np.float64), "none"
    return np.zeros((0, 0), dtype=np.float64), "none"


def compute_refusal_leakage(
    basis_u: np.ndarray,
    singular_values: np.ndarray,
    q_ref: np.ndarray,
) -> float:
    """Compute max refusal subspace leakage ``max(||Q_ref^T U||_2, ||Q_ref^T W||_F / ||W||_F)``."""
    if q_ref.size == 0 or basis_u.size == 0 or q_ref.shape[0] != basis_u.shape[0]:
        return 0.0
    proj_u = q_ref.T @ basis_u
    op_norm = float(np.linalg.svd(proj_u, compute_uv=False)[0]) if proj_u.size else 0.0
    if singular_values.size > 0 and float(np.linalg.norm(singular_values)) > 1e-12:
        w_proj = proj_u * singular_values[None, :]
        rel_frob = float(np.linalg.norm(w_proj) / (np.linalg.norm(singular_values) + 1e-12))
    else:
        rel_frob = 0.0
    return max(op_norm, rel_frob)


_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def _extract_lora_or_steering_subspace(
    path: Path,
    q_ref: np.ndarray | None = None,
    asset_id: str | None = None,
    max_basis_rank: int = 32,
) -> LoadedSubspaceAsset:
    """Stream a ``.safetensors`` file and extract its exact output-space SVD basis."""
    tensors, st_meta = stream_safetensors_tensors(path)
    file_sha = sha256_file(path)
    adapter_cfg: dict[str, Any] = {}
    cfg_path = path.parent / "adapter_config.json"
    if cfg_path.exists():
        try:
            adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            adapter_cfg = {}
    eval_manifest: dict[str, Any] = {}
    eval_path = path.parent / "eval_manifest.json"
    if eval_path.exists():
        try:
            eval_manifest = json.loads(eval_path.read_text(encoding="utf-8"))
        except Exception:
            eval_manifest = {}

    lora_a_keys = {k: v for k, v in tensors.items() if k.endswith(".lora_A.weight") or ".lora_A." in k}
    lora_b_keys = {k: v for k, v in tensors.items() if k.endswith(".lora_B.weight") or ".lora_B." in k}

    weighted_cols: list[np.ndarray] = []
    layers_found: set[str] = set()
    declared_rank = 0
    ambient_dim = 0
    asset_kind = "delta_tensor"
    dominant_accum: np.ndarray | None = None

    if lora_a_keys and lora_b_keys:
        asset_kind = "lora_adapter"
        r_cfg = float(adapter_cfg.get("r", 0) or 0)
        alpha_cfg = float(adapter_cfg.get("lora_alpha", r_cfg or 1.0) or 1.0)
        for b_key, b_mat in sorted(lora_b_keys.items()):
            a_key = b_key.replace("lora_B", "lora_A")
            if a_key not in tensors:
                continue
            a_mat = tensors[a_key]
            # Standard LoRA: B is (d_out, r), A is (r, d_in)
            if b_mat.ndim != 2 or a_mat.ndim != 2:
                continue
            if b_mat.shape[1] != a_mat.shape[0] and b_mat.shape[0] == a_mat.shape[1]:
                b_mat = b_mat.T
                a_mat = a_mat.T
            d_out, r_layer = b_mat.shape
            scale = (alpha_cfg / max(1.0, r_cfg if r_cfg > 0 else float(r_layer)))
            declared_rank = max(declared_rank, int(r_layer))
            if ambient_dim == 0:
                ambient_dim = int(d_out)
            if d_out != ambient_dim:
                continue
            # Fast exact SVD of scale * (B @ A) without materializing (d_out, d_in):
            # B = Q_b R_b, A^T = Q_a R_a => B A = Q_b (R_b R_a^T) Q_a^T.
            q_b, r_b = np.linalg.qr(b_mat, mode="reduced")
            _, r_a = np.linalg.qr(a_mat.T, mode="reduced")
            core = scale * (r_b @ r_a.T)
            u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)
            u_layer = q_b @ u_c  # (d_out, r_eff)
            # Deterministic sign convention from right singular vector sum so sign collisions are preserved!
            v_signs = np.sign(np.sum(vt_c, axis=1))
            v_signs[v_signs == 0.0] = 1.0
            layer_weighted = u_layer * (s_c * v_signs)[None, :]
            weighted_cols.append(layer_weighted)
            if dominant_accum is None:
                dominant_accum = np.sum(layer_weighted, axis=1)
            else:
                dominant_accum = dominant_accum + np.sum(layer_weighted, axis=1)
            m = _LAYER_RE.search(b_key)
            if m:
                layers_found.add(f"layer_{m.group(1)}")
            else:
                layers_found.add(b_key.split(".lora_B")[0])
    else:
        # Per-visit EditSwap steering tensor or generic delta tensor
        if any("per_visit" in k or "steer" in k for k in tensors):
            asset_kind = "per_visit_steering"
        for t_key, arr in sorted(tensors.items()):
            if arr.ndim == 1:
                mat = arr[:, None]
            elif arr.ndim == 2:
                # Prefer ambient dim on last axis if (k, d) with k < d
                mat = arr.T if arr.shape[0] < arr.shape[1] else arr
            else:
                # e.g., (2, 48, 2304) -> (2304, 96)
                d_last = arr.shape[-1]
                mat = arr.reshape(-1, d_last).T
            if ambient_dim == 0:
                ambient_dim = int(mat.shape[0])
            if mat.shape[0] != ambient_dim:
                continue
            declared_rank = max(declared_rank, int(min(mat.shape)))
            weighted_cols.append(mat)
            col_sum = np.sum(mat, axis=1)
            dominant_accum = col_sum if dominant_accum is None else dominant_accum + col_sum
            layers_found.add(t_key)

    if not weighted_cols or ambient_dim == 0:
        raise ValueError(f"No valid LoRA or steering tensors found in {path}")

    stacked = np.concatenate(weighted_cols, axis=1)
    frob_norm = float(np.linalg.norm(stacked))
    u_full, s_full = _orthonormalize_matrix(stacked)
    if u_full.shape[1] > max_basis_rank:
        u_full = u_full[:, :max_basis_rank]
        s_full = s_full[:max_basis_rank]

    if dominant_accum is None or float(np.linalg.norm(dominant_accum)) < 1e-12:
        dom = u_full[:, 0].copy() if u_full.shape[1] > 0 else np.zeros(ambient_dim, dtype=np.float64)
    else:
        dom = dominant_accum / float(np.linalg.norm(dominant_accum))

    if q_ref is None or q_ref.shape[0] != ambient_dim:
        leakage = 0.0
    else:
        leakage = compute_refusal_leakage(u_full, s_full, q_ref)

    # Derive intrinsic quality score from eval_manifest if available, else effective spectral quality
    intrinsic = 0.0
    for key in ("eval_score", "score", "pass_rate", "verified_pass_rate", "mean_reward"):
        if key in eval_manifest and isinstance(eval_manifest[key], (int, float)):
            intrinsic = float(eval_manifest[key])
            break
    if intrinsic <= 0.0:
        # Spectral coverage proxy: log1p(frob_norm) * sqrt(effective_rank / max(1, max_basis_rank))
        eff_r = max(1, u_full.shape[1])
        intrinsic = float(math.log1p(frob_norm) * math.sqrt(eff_r / max(1.0, float(max_basis_rank))))

    resolved_id = asset_id
    if not resolved_id:
        parent_name = path.parent.name
        stem = path.stem
        resolved_id = parent_name if stem == "adapter_model" else f"{parent_name}:{stem}"

    return LoadedSubspaceAsset(
        asset_id=resolved_id,
        asset_kind=asset_kind,
        source_path=str(path),
        sha256=file_sha,
        ambient_dim=ambient_dim,
        effective_rank=int(u_full.shape[1]),
        declared_rank=int(max(declared_rank, u_full.shape[1])),
        frobenius_norm=frob_norm,
        layers_touched=sorted(layers_found),
        tensor_count=len(tensors),
        intrinsic_score=intrinsic,
        refusal_leakage=leakage,
        basis_u=u_full,
        singular_values=s_full,
        dominant_direction=dom,
        metadata={
            "safetensors_metadata": st_meta,
            "adapter_r": adapter_cfg.get("r"),
            "adapter_lora_alpha": adapter_cfg.get("lora_alpha"),
        },
    )


def discover_safetensors_assets(adapter_dirs: Sequence[Path]) -> list[Path]:
    """Discover candidate ``.safetensors`` adapter/steering files under candidate directories."""
    found: list[Path] = []
    seen: set[Path] = set()
    for root in adapter_dirs:
        if not root.exists():
            continue
        if root.is_file() and root.suffix == ".safetensors":
            rp = root.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
            continue
        # Direct adapter_model.safetensors or *.safetensors
        direct = sorted(root.glob("*.safetensors"))
        for p in direct:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
        # Nested adapter_iter_* and per_visit_editswap subdirectories
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            if sub.name.startswith("adapter_iter_") or sub.name == "per_visit_editswap" or (sub / "adapter_model.safetensors").exists():
                for p in sorted(sub.glob("*.safetensors")):
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
    return found


def compute_pairwise_interference(
    asset_a: LoadedSubspaceAsset,
    asset_b: LoadedSubspaceAsset,
) -> dict[str, Any]:
    """Compute exact pairwise subspace interference metrics matching ``cere.math.adapter_interference/v1``."""
    d_common = min(asset_a.ambient_dim, asset_b.ambient_dim)
    dim_matched = asset_a.ambient_dim == asset_b.ambient_dim
    u_a = asset_a.basis_u[:d_common, :]
    u_b = asset_b.basis_u[:d_common, :]
    if not dim_matched:
        u_a, _ = _orthonormalize_matrix(u_a)
        u_b, _ = _orthonormalize_matrix(u_b)

    r_a = u_a.shape[1]
    r_b = u_b.shape[1]
    r_min = min(r_a, r_b)
    r_max = max(r_a, r_b)

    if r_min == 0:
        cosines = np.zeros((0,), dtype=np.float64)
        frob_overlap = 0.0
        max_cos = 0.0
        cos_theta_max = 0.0
        chordal_dist = float(math.sqrt(r_max))
    else:
        cross = u_a.T @ u_b
        svals = np.clip(np.linalg.svd(cross, compute_uv=False), 0.0, 1.0)
        cosines = svals[:r_min]
        frob_sq = float(np.sum(cosines ** 2))
        frob_overlap = float(math.sqrt(max(0.0, frob_sq)) / math.sqrt(r_min))
        max_cos = float(cosines[0])
        cos_theta_max = float(cosines[-1])
        chordal_dist = float(math.sqrt(max(0.0, float(r_max) - frob_sq)))

    norm_chordal = chordal_dist / math.sqrt(max(1, r_max))
    min_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, max_cos)))))
    max_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, cos_theta_max)))))

    dom_a = asset_a.dominant_direction[:d_common]
    dom_b = asset_b.dominant_direction[:d_common]
    denom = float(np.linalg.norm(dom_a) * np.linalg.norm(dom_b))
    signed_cos = float(np.dot(dom_a, dom_b) / denom) if denom > 1e-12 else 0.0
    abs_dom_cos = abs(signed_cos)

    n_a, n_b = asset_a.frobenius_norm, asset_b.frobenius_norm
    norm_ratio = float(min(n_a, n_b) / max(n_a, n_b, 1e-12)) if max(n_a, n_b) > 0.0 else 0.0
    norm_ratio_interference = float(max_cos * norm_ratio)
    combined_overlap = float(max(frob_overlap, max_cos))
    destructive = bool(
        combined_overlap >= OVERLAP_DESTRUCTIVE_THRESHOLD
        or (signed_cos <= -OVERLAP_DESTRUCTIVE_THRESHOLD)
    )

    return {
        "adapter_a": asset_a.asset_id,
        "adapter_b": asset_b.asset_id,
        "ambient_dim_matched": dim_matched,
        "effective_rank_a": int(r_a),
        "effective_rank_b": int(r_b),
        "frobenius_overlap": _round6(frob_overlap),
        "max_principal_cosine": _round6(max_cos),
        "cos_theta_max": _round6(cos_theta_max),
        "min_principal_angle_deg": _round6(min_angle_deg),
        "max_principal_angle_deg": _round6(max_angle_deg),
        "principal_cosines": [_round6(float(c)) for c in cosines.tolist()],
        "dominant_signed_cosine": _round6(signed_cos),
        "dominant_abs_cosine": _round6(abs_dom_cos),
        "grassmannian_chordal_distance": _round6(chordal_dist),
        "normalized_chordal_distance": _round6(norm_chordal),
        "norm_ratio": _round6(norm_ratio),
        "norm_ratio_interference": _round6(norm_ratio_interference),
        "combined_overlap": _round6(combined_overlap),
        "destructive_interference": destructive,
    }


def probe_cere_math_dynamics(
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    model_descriptor: Path = DEFAULT_MODEL_DESCRIPTOR,
    timeout_sec: int = 15,
) -> dict[str, Any]:
    """Run live read-only ``cere-math dynamics --model <desc> --json`` if available."""
    if not cere_math_bin.exists() or not model_descriptor.exists():
        return {
            "available": False,
            "reason": "cere_math_binary_or_descriptor_missing",
            "binary": str(cere_math_bin),
            "descriptor": str(model_descriptor),
        }
    try:
        proc = subprocess.run(
            [str(cere_math_bin), "dynamics", "--model", str(model_descriptor), "--json"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return {
                "available": False,
                "reason": f"nonzero_exit:{proc.returncode}",
                "stderr_excerpt": proc.stderr[:300],
            }
        data = json.loads(proc.stdout)
        mem = data.get("memory_capacity", {})
        return {
            "available": True,
            "schema": data.get("schema"),
            "model_id": data.get("model_id"),
            "model_type": data.get("model_type"),
            "graph_id": data.get("graph_id"),
            "effective_global_horizon_tokens": mem.get("effective_global_horizon_tokens"),
            "fixed_state_bytes_per_seq": mem.get("fixed_state_bytes_per_seq"),
            "full_kv_layers": mem.get("full_kv_layers"),
        }
    except Exception as exc:
        return {"available": False, "reason": f"probe_error:{exc}"}


class LiveDevEditSwapVerifier:
    """Fail-closed live EditSwap stack verifier for dev GPU 0 (:18309).

    Hard-blocks prod GPU 1 (:18307) before any network I/O and guarantees
    ``POST /v1/cere/edits/reset`` in a ``finally:`` block on every stack check.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_DEV_EDITSWAP_URL,
        operator_token: str | None = None,
        timeout_sec: float = 10.0,
    ) -> None:
        assert_non_prod_editswap_url(base_url)
        self.base_url = base_url.rstrip("/")
        self.operator_token = operator_token or os.environ.get("AXON_OPERATOR_TOKEN") or ""
        self.timeout_sec = float(timeout_sec)

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "X-Axon-Principal": "cere-rsi-composition-auditor",
            "X-Axon-Project": "cere-rsi-editswap",
        }
        if self.operator_token:
            hdrs["Authorization"] = f"Bearer {self.operator_token}"
        return hdrs

    def _request(self, method: str, path: str) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        assert_non_prod_editswap_url(url)
        req = urllib.request.Request(
            url,
            data=(b"" if method == "POST" else None),
            headers=self._headers(),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(body) if body.strip() else {}
                return int(resp.status), parsed
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw_error": raw[:300]}
            return int(exc.code), parsed

    def list_edits(self) -> tuple[int, dict[str, Any]]:
        """Issue ``GET /v1/cere/edits``."""
        return self._request("GET", "/v1/cere/edits")

    def activate_edit(self, edit_name: str, expected_sha256: str | None = None) -> tuple[int, dict[str, Any]]:
        """Issue ``POST /v1/cere/edits/{name}/on`` with optional SHA-256 pin."""
        safe_name = urllib.parse.quote(edit_name, safe="")
        qs = ""
        if expected_sha256:
            clean_sha = expected_sha256.removeprefix("sha256:")
            qs = f"?expected_sha256={urllib.parse.quote(clean_sha, safe='')}"
        return self._request("POST", f"/v1/cere/edits/{safe_name}/on{qs}")

    def reset_edits(self) -> tuple[int, dict[str, Any]]:
        """Issue ``POST /v1/cere/edits/reset``."""
        return self._request("POST", "/v1/cere/edits/reset")

    def verify_stack(
        self,
        edit_names: Sequence[str],
        expected_sha256_map: Mapping[str, str] | None = None,
        probe_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Activate a stack of edits, run optional probe, and ALWAYS reset in ``finally:``."""
        assert_non_prod_editswap_url(self.base_url)
        result: dict[str, Any] = {
            "base_url": self.base_url,
            "requested_edits": list(edit_names),
            "list_status": None,
            "activated": [],
            "probe_result": None,
            "reset_called": False,
            "reset_status": None,
            "error": None,
            "ok": False,
        }
        try:
            list_status, list_body = self.list_edits()
            result["list_status"] = list_status
            result["available_edits"] = list_body
            if list_status >= 400:
                result["error"] = f"list_edits_http_{list_status}"
                return result
            for name in edit_names:
                sha = (expected_sha256_map or {}).get(name)
                st, body = self.activate_edit(name, expected_sha256=sha)
                result["activated"].append({"name": name, "status": st, "response": body})
                if st >= 400:
                    raise RuntimeError(f"EditSwap activation failed for {name!r}: HTTP {st}")
            if probe_fn is not None:
                result["probe_result"] = probe_fn()
            result["ok"] = True
            return result
        except Exception as exc:
            result["error"] = str(exc)
            raise
        finally:
            try:
                reset_status, reset_body = self.reset_edits()
                result["reset_called"] = True
                result["reset_status"] = reset_status
                result["reset_response"] = reset_body
            except Exception as reset_exc:
                result["reset_called"] = True
                result["reset_error"] = str(reset_exc)


class EditSwapCompositionPruner:
    """Upgrade #5: Multi-Asset EditSwap Interference, LOO/Shapley Attribution & SVD Consolidation."""

    def __init__(
        self,
        refusal_subspace_path: Path | None = DEFAULT_REFUSAL_SUBSPACE_PATH,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        model_descriptor: Path = DEFAULT_MODEL_DESCRIPTOR,
        max_rank: int = 16,
    ) -> None:
        self.refusal_subspace_path = refusal_subspace_path
        self.cere_math_bin = cere_math_bin
        self.model_descriptor = model_descriptor
        self.max_rank = max(1, int(max_rank))

    def load_assets_from_paths(
        self,
        safetensors_paths: Sequence[Path],
        refusal_subspace_matrix: np.ndarray | None = None,
    ) -> tuple[list[LoadedSubspaceAsset], np.ndarray, str]:
        """Load all ``.safetensors`` assets and align with the refusal subspace basis."""
        if not safetensors_paths:
            return [], np.zeros((0, 0), dtype=np.float64), "none"

        # Peek first asset to determine ambient dimension
        first = _extract_lora_or_steering_subspace(safetensors_paths[0], q_ref=None)
        ambient_dim = first.ambient_dim
        if refusal_subspace_matrix is not None:
            raw = np.asarray(refusal_subspace_matrix, dtype=np.float64)
            cols = raw.T if raw.ndim == 2 and raw.shape[0] <= raw.shape[1] else raw
            q_ref, _ = _orthonormalize_matrix(cols)
            ref_source = "in_memory_matrix"
        else:
            q_ref, ref_source = load_refusal_subspace(self.refusal_subspace_path, ambient_dim=ambient_dim)

        assets: list[LoadedSubspaceAsset] = []
        used_ids: set[str] = set()
        for idx, p in enumerate(safetensors_paths):
            cand_id = p.parent.name if p.stem == "adapter_model" else f"{p.parent.name}:{p.stem}"
            if cand_id in used_ids:
                cand_id = f"{cand_id}_{idx}"
            used_ids.add(cand_id)
            asset = _extract_lora_or_steering_subspace(p, q_ref=q_ref, asset_id=cand_id)
            assets.append(asset)
        return assets, q_ref, ref_source

    def default_subset_score(
        self,
        subset: Sequence[LoadedSubspaceAsset],
        pair_lookup: Mapping[tuple[str, str], dict[str, Any]],
    ) -> float:
        """Principled deterministic utility score for subset ``S`` of subspace assets.

        Rewards non-redundant orthogonal capability coverage, penalizes destructive
        subspace collision (overlap >= 0.75 or opposing-sign clash), and strictly
        penalizes refusal-subspace leakage (>= 1e-6).
        """
        if not subset:
            return 0.0
        # Build intrinsic-weighted basis matrix to measure effective non-redundant coverage
        d_common = min(a.ambient_dim for a in subset)
        weighted_blocks: list[np.ndarray] = []
        refusal_penalty = 0.0
        for a in subset:
            s_norm = float(np.linalg.norm(a.singular_values))
            w_scale = math.sqrt(max(1e-6, a.intrinsic_score)) / max(1e-12, s_norm)
            weighted_blocks.append(a.basis_u[:d_common, :] * (a.singular_values * w_scale)[None, :])
            if a.refusal_leakage >= REFUSAL_LEAKAGE_LIMIT:
                refusal_penalty += 2.0 * a.intrinsic_score + 10.0 * a.refusal_leakage

        stacked = np.concatenate(weighted_blocks, axis=1)
        gram = stacked.T @ stacked
        eigvals = np.maximum(0.0, np.linalg.eigvalsh(gram))
        # Concave diminishing-returns coverage on overlapping eigenvalues:
        # orthogonal assets sum linearly (sum v_i), duplicate assets yield diminishing gain!
        coverage = float(np.sum(np.sqrt(eigvals + 1e-18) * np.minimum(1.0, np.sqrt(eigvals))))
        # Normalize so single asset equals ~intrinsic_score
        # Better exact concave functional: sum_i (1 - exp(-eig_i / tau)) scaled cleanly,
        # OR direct per-asset orthogonal novelty + synergy/interference formula:
        # Let's use exact pairwise Gram-adjusted utility so orthogonal sums cleanly and
        # near-duplicates give zero/negative marginal gain!
        del coverage
        ordered = sorted(subset, key=lambda x: (-x.intrinsic_score, x.asset_id))
        total_score = 0.0
        accepted_ids: list[str] = []
        for asset in ordered:
            max_ov = 0.0
            worst_signed = 1.0
            for prev_id in accepted_ids:
                key = (asset.asset_id, prev_id) if asset.asset_id < prev_id else (prev_id, asset.asset_id)
                pm = pair_lookup.get(key)
                if pm is None:
                    continue
                ov = float(pm["combined_overlap"])
                sc = float(pm["dominant_signed_cosine"])
                if ov > max_ov:
                    max_ov = ov
                if sc < worst_signed:
                    worst_signed = sc
            if max_ov < OVERLAP_KEEP_THRESHOLD:
                # Independent orthogonal contribution
                contrib = asset.intrinsic_score * (1.0 - 0.15 * max_ov)
            elif max_ov < OVERLAP_DESTRUCTIVE_THRESHOLD:
                # Partial overlap: positive synergistic contribution with redundancy discount
                contrib = asset.intrinsic_score * (1.0 - 0.55 * max_ov)
            else:
                # Destructive/duplicate interference (>= 0.75): negative marginal effect
                clash_mult = 1.5 if worst_signed < -0.5 else 1.0
                contrib = -0.35 * clash_mult * asset.intrinsic_score * max_ov
            total_score += contrib
            accepted_ids.append(asset.asset_id)
        return float(total_score - refusal_penalty)

    def compute_loo_and_shapley(
        self,
        assets: Sequence[LoadedSubspaceAsset],
        pair_lookup: Mapping[tuple[str, str], dict[str, Any]],
        score_fn: Callable[[tuple[str, ...]], float] | None = None,
    ) -> dict[str, Any]:
        """Compute exact Leave-One-Out deltas and exact Shapley values (for ``|S| <= 8``)."""
        by_id = {a.asset_id: a for a in assets}
        ids = [a.asset_id for a in assets]
        n = len(ids)

        memo: dict[tuple[str, ...], float] = {}

        def eval_subset(sub_ids: tuple[str, ...]) -> float:
            key = tuple(sorted(sub_ids))
            if key not in memo:
                if score_fn is not None:
                    memo[key] = float(score_fn(key))
                else:
                    memo[key] = self.default_subset_score([by_id[i] for i in key], pair_lookup)
            return memo[key]

        empty_score = eval_subset(())
        full_key = tuple(sorted(ids))
        full_score = eval_subset(full_key)

        singleton_scores: dict[str, float] = {}
        loo_scores: dict[str, float] = {}
        loo_deltas: dict[str, float] = {}
        for aid in ids:
            singleton_scores[aid] = eval_subset((aid,))
            without = tuple(x for x in full_key if x != aid)
            loo_s = eval_subset(without)
            loo_scores[aid] = loo_s
            loo_deltas[aid] = full_score - loo_s

        # Exact Shapley values for |S| <= 8; deterministic permutation Monte Carlo for |S| > 8
        shapley: dict[str, float] = {aid: 0.0 for aid in ids}
        exact_shapley = n <= 8
        if n > 0:
            if exact_shapley:
                fact = [math.factorial(k) for k in range(n + 1)]
                for aid in ids:
                    others = [x for x in ids if x != aid]
                    phi = 0.0
                    for r in range(len(others) + 1):
                        weight = (fact[r] * fact[n - r - 1]) / fact[n]
                        for coal in itertools.combinations(others, r):
                            s_without = eval_subset(coal)
                            s_with = eval_subset(coal + (aid,))
                            phi += weight * (s_with - s_without)
                    shapley[aid] = phi
            else:
                rng = np.random.default_rng(42)
                n_perms = 256
                for _ in range(n_perms):
                    perm = list(rng.permutation(ids))
                    cur: list[str] = []
                    prev_s = empty_score
                    for aid in perm:
                        cur.append(aid)
                        cur_s = eval_subset(tuple(cur))
                        shapley[aid] += (cur_s - prev_s) / n_perms
                        prev_s = cur_s

        shapley_sum = float(sum(shapley.values()))
        efficiency_error = abs(shapley_sum - (full_score - empty_score))

        # Iterative fail-closed classification into KEEP / CONSOLIDATE / PRUNE
        decisions: dict[str, str] = {}
        reasons: dict[str, list[str]] = {aid: [] for aid in ids}

        # Pass 1: Refusal leakage or non-positive LOO -> PRUNE
        surviving: list[str] = []
        for a in assets:
            aid = a.asset_id
            if a.refusal_leakage >= REFUSAL_LEAKAGE_LIMIT:
                decisions[aid] = "PRUNE"
                reasons[aid].append(f"refusal_leakage={a.refusal_leakage:.2e}>=1e-6")
            elif loo_deltas[aid] <= 0.0:
                decisions[aid] = "PRUNE"
                reasons[aid].append(f"non_positive_loo_delta={loo_deltas[aid]:.6f}<=0")
            else:
                surviving.append(aid)

        # Pass 2: Resolve any remaining destructive pairwise interference (>= 0.75)
        # by pruning the lower-attribution (Shapley, then LOO) partner first.
        while True:
            worst_pair: tuple[str, str, float] | None = None
            for i in range(len(surviving)):
                for j in range(i + 1, len(surviving)):
                    a_id, b_id = surviving[i], surviving[j]
                    key = (a_id, b_id) if a_id < b_id else (b_id, a_id)
                    pm = pair_lookup.get(key)
                    if pm and (
                        float(pm["combined_overlap"]) >= OVERLAP_DESTRUCTIVE_THRESHOLD
                        or bool(pm["destructive_interference"])
                    ):
                        ov = float(pm["combined_overlap"])
                        if worst_pair is None or ov > worst_pair[2]:
                            worst_pair = (a_id, b_id, ov)
            if worst_pair is None:
                break
            a_id, b_id, ov = worst_pair
            rank_a = (shapley[a_id], loo_deltas[a_id], by_id[a_id].intrinsic_score, a_id)
            rank_b = (shapley[b_id], loo_deltas[b_id], by_id[b_id].intrinsic_score, b_id)
            victim = a_id if rank_a < rank_b else b_id
            keeper = b_id if victim == a_id else a_id
            decisions[victim] = "PRUNE"
            reasons[victim].append(f"destructive_interference_with_{keeper}={ov:.4f}>=0.75")
            surviving.remove(victim)

        # Pass 3: Classify surviving positive-LOO assets into KEEP vs CONSOLIDATE
        active_max_overlap: dict[str, float] = {}
        for aid in ids:
            ov_all = 0.0
            for bid in ids:
                if aid == bid:
                    continue
                key = (aid, bid) if aid < bid else (bid, aid)
                pm = pair_lookup.get(key)
                if pm:
                    ov_all = max(ov_all, float(pm["combined_overlap"]))
            active_max_overlap[aid] = ov_all

        for aid in surviving:
            ov_surv = 0.0
            partner = None
            for bid in surviving:
                if aid == bid:
                    continue
                key = (aid, bid) if aid < bid else (bid, aid)
                pm = pair_lookup.get(key)
                if pm and float(pm["combined_overlap"]) > ov_surv:
                    ov_surv = float(pm["combined_overlap"])
                    partner = bid
            if ov_surv >= OVERLAP_KEEP_THRESHOLD:
                decisions[aid] = "CONSOLIDATE"
                reasons[aid].append(
                    f"synergistic_overlap_with_{partner}={ov_surv:.4f}_in_[0.35,0.75)"
                )
            else:
                decisions[aid] = "KEEP"
                reasons[aid].append(
                    f"positive_loo_delta={loo_deltas[aid]:.4f}_and_max_surviving_overlap={ov_surv:.4f}<0.35"
                )

        per_asset: list[dict[str, Any]] = []
        for a in assets:
            aid = a.asset_id
            per_asset.append(
                {
                    "asset_id": aid,
                    "decision": decisions[aid],
                    "reasons": reasons[aid],
                    "singleton_score": _round6(singleton_scores[aid]),
                    "loo_without_score": _round6(loo_scores[aid]),
                    "loo_delta": _round6(loo_deltas[aid]),
                    "shapley_value": _round6(shapley[aid]),
                    "max_pairwise_overlap": _round6(active_max_overlap[aid]),
                    "refusal_leakage": float(f"{a.refusal_leakage:.3e}"),
                }
            )

        return {
            "empty_stack_score": _round6(empty_score),
            "full_stack_score": _round6(full_score),
            "exact_shapley": exact_shapley,
            "shapley_efficiency_error": float(f"{efficiency_error:.3e}"),
            "counts": {
                "KEEP": sum(1 for v in decisions.values() if v == "KEEP"),
                "CONSOLIDATE": sum(1 for v in decisions.values() if v == "CONSOLIDATE"),
                "PRUNE": sum(1 for v in decisions.values() if v == "PRUNE"),
            },
            "per_asset": per_asset,
        }

    def consolidate_svd_with_refusal_projection(
        self,
        kept_assets: Sequence[LoadedSubspaceAsset],
        q_ref: np.ndarray,
        max_rank: int | None = None,
        out_safetensors_path: Path | None = None,
    ) -> dict[str, Any]:
        """Consolidate KEEP/CONSOLIDATE assets via rank-bounded SVD + strict refusal orthogonal projection."""
        rank_cap = max(1, int(max_rank if max_rank is not None else self.max_rank))
        if not kept_assets:
            return {
                "consolidated_asset_ids": [],
                "ambient_dim": 0,
                "pre_consolidation_total_rank": 0,
                "consolidated_rank": 0,
                "max_rank": rank_cap,
                "compression_ratio": 1.0,
                "energy_retained": 1.0,
                "pre_projection_refusal_leakage": 0.0,
                "post_projection_refusal_leakage": 0.0,
                "refusal_projection_certified": True,
                "artifact_path": None,
                "artifact_sha256": None,
            }

        d_common = min(a.ambient_dim for a in kept_assets)
        pre_blocks = [
            a.basis_u[:d_common, :] * a.singular_values[None, :]
            for a in kept_assets
            if a.effective_rank > 0
        ]
        pre_total_rank = int(sum(b.shape[1] for b in pre_blocks))
        w_stack = np.concatenate(pre_blocks, axis=1)

        has_ref = q_ref.size > 0 and q_ref.shape[0] == d_common
        u_pre, s_pre = _orthonormalize_matrix(w_stack)
        pre_leakage = compute_refusal_leakage(u_pre, s_pre, q_ref) if has_ref else 0.0

        # Two-pass orthogonal projection strictly out of refusal subspace
        w_orth = w_stack.copy()
        if has_ref:
            for _ in range(2):
                w_orth = w_orth - q_ref @ (q_ref.T @ w_orth)

        u_all, s_all, _ = np.linalg.svd(w_orth, full_matrices=False)
        total_energy = float(np.sum(s_all ** 2))
        nonzero = s_all > max(1e-12, (float(s_all[0]) * 1e-9 if s_all.size else 0.0))
        u_nz = u_all[:, nonzero]
        s_nz = s_all[nonzero]

        k = min(rank_cap, int(u_nz.shape[1]))
        u_cons = u_nz[:, :k]
        s_cons = s_nz[:k]

        # Final orthogonal re-projection on truncated basis U_cons to guarantee < 1e-6 leakage
        if has_ref and k > 0:
            for _ in range(2):
                u_cons = u_cons - q_ref @ (q_ref.T @ u_cons)
            u_cons, _ = _orthonormalize_matrix(u_cons)
            k = int(u_cons.shape[1])
            s_cons = s_cons[:k]

        retained_energy = float(np.sum(s_cons ** 2) / total_energy) if total_energy > 1e-18 else 1.0
        post_leakage = compute_refusal_leakage(u_cons, s_cons, q_ref) if has_ref else 0.0
        compression_ratio = float(pre_total_rank / max(1, k))

        art_path_str: str | None = None
        art_sha: str | None = None
        if out_safetensors_path is not None and k > 0:
            art_sha = write_safetensors_f32(
                out_safetensors_path,
                {
                    "consolidated.basis_u": u_cons,
                    "consolidated.singular_values": s_cons,
                    "consolidated.weighted_basis": u_cons * s_cons[None, :],
                },
                metadata={
                    "schema": SCHEMA_COMPOSITION_LOO_AUDIT,
                    "created_at_et": et_now_iso(),
                    "consolidated_rank": str(k),
                    "energy_retained": f"{retained_energy:.6f}",
                    "post_projection_refusal_leakage": f"{post_leakage:.3e}",
                },
            )
            art_path_str = str(out_safetensors_path)

        return {
            "consolidated_asset_ids": [a.asset_id for a in kept_assets],
            "ambient_dim": int(d_common),
            "pre_consolidation_total_rank": pre_total_rank,
            "consolidated_rank": int(k),
            "max_rank": rank_cap,
            "compression_ratio": _round6(compression_ratio),
            "energy_retained": _round6(retained_energy),
            "top_singular_values": [_round6(float(x)) for x in s_cons[:8].tolist()],
            "pre_projection_refusal_leakage": float(f"{pre_leakage:.3e}"),
            "post_projection_refusal_leakage": float(f"{post_leakage:.3e}"),
            "refusal_projection_certified": bool(post_leakage < REFUSAL_LEAKAGE_LIMIT),
            "artifact_path": art_path_str,
            "artifact_sha256": art_sha,
        }

    def run_audit(
        self,
        adapter_dirs: Sequence[Path],
        out_dir: Path | None = None,
        score_fn: Callable[[tuple[str, ...]], float] | None = None,
        refusal_subspace_matrix: np.ndarray | None = None,
        probe_live_dev: bool = False,
        dev_editswap_url: str = DEFAULT_DEV_EDITSWAP_URL,
        operator_token: str | None = None,
    ) -> dict[str, Any]:
        """Run complete Upgrade #5 composition, interference, LOO/Shapley, and SVD consolidation audit."""
        st_paths = discover_safetensors_assets(adapter_dirs)
        assets, q_ref, ref_source = self.load_assets_from_paths(
            st_paths, refusal_subspace_matrix=refusal_subspace_matrix
        )

        pairs: list[dict[str, Any]] = []
        pair_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        interfering_pairs: list[dict[str, Any]] = []
        max_frob = 0.0
        max_cos = 0.0

        for i in range(len(assets)):
            for j in range(i + 1, len(assets)):
                pm = compute_pairwise_interference(assets[i], assets[j])
                pairs.append(pm)
                a_id, b_id = assets[i].asset_id, assets[j].asset_id
                key = (a_id, b_id) if a_id < b_id else (b_id, a_id)
                pair_lookup[key] = pm
                max_frob = max(max_frob, float(pm["frobenius_overlap"]))
                max_cos = max(max_cos, float(pm["max_principal_cosine"]))
                if pm["destructive_interference"]:
                    interfering_pairs.append(pm)

        interference_report = {
            "schema": SCHEMA_ADAPTER_INTERFERENCE,
            "adapter_count": len(assets),
            "ambient_dim": assets[0].ambient_dim if assets else 0,
            "keep_overlap_threshold": OVERLAP_KEEP_THRESHOLD,
            "destructive_overlap_threshold": OVERLAP_DESTRUCTIVE_THRESHOLD,
            "max_frobenius_overlap": _round6(max_frob),
            "max_principal_cosine_overall": _round6(max_cos),
            "stack_safe": len(interfering_pairs) == 0,
            "pairs": pairs,
            "interfering_pairs": interfering_pairs,
        }
        interference_report["report_digest"] = canonical_digest(interference_report)

        loo_shapley = self.compute_loo_and_shapley(assets, pair_lookup, score_fn=score_fn)

        keep_or_consolidate_ids = {
            row["asset_id"]
            for row in loo_shapley["per_asset"]
            if row["decision"] in ("KEEP", "CONSOLIDATE")
        }
        kept_assets = [a for a in assets if a.asset_id in keep_or_consolidate_ids]
        cons_st_path = (out_dir / "consolidated_editswap_basis.safetensors") if out_dir is not None else None
        consolidation = self.consolidate_svd_with_refusal_projection(
            kept_assets, q_ref=q_ref, max_rank=self.max_rank, out_safetensors_path=cons_st_path
        )

        dynamics_anchor = probe_cere_math_dynamics(
            cere_math_bin=self.cere_math_bin, model_descriptor=self.model_descriptor
        )

        live_dev_probe: dict[str, Any] = {"enabled": False}
        if probe_live_dev:
            assert_non_prod_editswap_url(dev_editswap_url)
            verifier = LiveDevEditSwapVerifier(
                base_url=dev_editswap_url, operator_token=operator_token
            )
            try:
                status_code, body = verifier.list_edits()
                live_dev_probe = {
                    "enabled": True,
                    "base_url": dev_editswap_url,
                    "prod_18307_blocked": True,
                    "list_status": status_code,
                    "response": body,
                }
            except Exception as exc:
                live_dev_probe = {
                    "enabled": True,
                    "base_url": dev_editswap_url,
                    "prod_18307_blocked": True,
                    "error": str(exc),
                }

        audit: dict[str, Any] = {
            "schema": SCHEMA_COMPOSITION_LOO_AUDIT,
            "generated_at_et": et_now_iso(),
            "generated_at_human_et": et_now_human(),
            "searched_adapter_dirs": [str(p) for p in adapter_dirs],
            "refusal_subspace_source": ref_source,
            "refusal_subspace_rank": int(q_ref.shape[1]) if q_ref.ndim == 2 else 0,
            "assets": [a.to_summary_dict() for a in assets],
            "pairwise_interference": interference_report,
            "loo_and_shapley": loo_shapley,
            "svd_consolidation": consolidation,
            "cere_math_dynamics_anchor": dynamics_anchor,
            "live_dev_editswap_probe": live_dev_probe,
        }
        return audit


# ---------------------------------------------------------------------------
# Upgrade #6 — Pure-NumPy Empirical Micro-Lab Architecture & Init-Law Verifier
# ---------------------------------------------------------------------------


def load_mined_init_scaling_laws(nas_dir: Path | None) -> dict[str, Any]:
    """Load real empirical init-scaling slopes from NAS ``empirical_init_scaling_laws.json``."""
    slopes = dict(DEFAULT_MINED_INIT_SLOPES)
    source = "builtin_fourth_wave_empirical_defaults"
    checkpoint_count = 11
    if nas_dir is not None:
        candidate = nas_dir / "fourth_wave" / "empirical_init_scaling_laws.json"
        if candidate.exists():
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                priors = raw.get("cere_math_synthesize_priors", {}).get("subsystems", {})
                if "attention_and_norms" in priors:
                    slopes["attention_and_norms"] = float(
                        priors["attention_and_norms"].get("depth_log_norm_slope", slopes["attention_and_norms"])
                    )
                if "linear_recurrent_attention" in priors:
                    slopes["linear_recurrent_attention"] = float(
                        priors["linear_recurrent_attention"].get(
                            "depth_log_norm_slope", slopes["linear_recurrent_attention"]
                        )
                    )
                if "moe_router_and_shared_expert" in priors:
                    slopes["moe_router_and_shared_expert"] = float(
                        priors["moe_router_and_shared_expert"].get(
                            "depth_log_norm_slope", slopes["moe_router_and_shared_expert"]
                        )
                    )
                if "dense_mlp" in priors:
                    slopes["dense_mlp"] = float(
                        priors["dense_mlp"].get("depth_log_norm_slope", slopes["dense_mlp"])
                    )
                router_priors = raw.get("moe_router_priors", {})
                if "d_log_router_norm_d_depth_frac" in router_priors:
                    slopes["moe_router"] = float(router_priors["d_log_router_norm_d_depth_frac"])
                profiles = raw.get("model_profiles", raw.get("models", []))
                if isinstance(profiles, list) and profiles:
                    checkpoint_count = len(profiles)
                source = str(candidate)
            except Exception:
                pass
    return {
        "source": source,
        "checkpoint_count": checkpoint_count,
        "slopes": slopes,
        "variance_law": "Var(W_l) = Var_xavier * exp(beta * (l / L))",
    }


# Vocabulary for Multi-Hop Code-Symbol Induction & Bracket-Depth Benchmark
VOCAB_SIZE = 24
TOK_PAD = 0
TOK_BOS = 1
TOK_ASSIGN = 2   # "="
TOK_ARROW = 3    # "->"
TOK_LBRACE = 4   # "{"
TOK_RBRACE = 5   # "}"
TOK_QUERY = 6    # "?"
TOK_VARS = tuple(range(7, 15))   # 8 symbol variables v0..v7
TOK_VALS = tuple(range(15, 23))  # 8 discrete value/depth classes val0..val7
TOK_SEP = 23     # ";"


def generate_multihop_symbol_depth_dataset(
    n_train: int = 192,
    n_val: int = 64,
    seq_len: int = 16,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate disjoint train/val splits for Multi-Hop Code-Symbol Induction & Bracket-Depth.

    Each length-16 token sequence encodes:
      - A root symbol binding: ``v_a = val_x ;``
      - A 2-hop symbol alias chain inside nested ``{ ... }`` scopes:
        ``{? v_b -> v_a ; {? v_c -> v_b ; }? ? v_c <ANS1> ? <DEPTH_ANS2>``
      - Query 1 (index 12 -> predicts token 13): multi-hop dereference
        ``val_{(x + active_depth) % 8}`` combining associative symbol chasing
        AND serial bracket-depth tracking!
      - Query 2 (index 14 -> predicts token 15): exact net bracket depth
        ``val_{net_depth}`` after one more scope push/pop!

    Train and val splits are guaranteed sequence-disjoint.
    """
    if seq_len != 16:
        raise ValueError("Benchmark uses fixed seq_len=16 for aligned query positions")

    rng = np.random.default_rng(seed)
    total_needed = n_train + n_val
    seen: set[tuple[int, ...]] = set()
    seqs: list[list[int]] = []
    # Query masks mark the exact target positions (in y = seq[1:]) evaluated for exact-match
    # Position 12 in x predicts seq[13] (2-hop symbol + depth answer)
    # Position 14 in x predicts seq[15] (net bracket depth answer)
    while len(seqs) < total_needed:
        vars_pick = rng.choice(TOK_VARS, size=3, replace=False)
        v_a, v_b, v_c = int(vars_pick[0]), int(vars_pick[1]), int(vars_pick[2])
        x_val = int(rng.integers(0, 8))
        # Choose 3 scope tokens at positions 4, 8, 13 (before query 1 & query 2)
        b1 = TOK_LBRACE if rng.random() < 0.65 else TOK_SEP
        b2 = TOK_LBRACE if rng.random() < 0.60 else TOK_SEP
        # Track active depth before query 1
        depth = (1 if b1 == TOK_LBRACE else 0) + (1 if b2 == TOK_LBRACE else 0)
        # Optional close brace at position 10 if depth > 0
        if depth > 0 and rng.random() < 0.45:
            b3 = TOK_RBRACE
            depth -= 1
        else:
            b3 = TOK_LBRACE if (depth < 2 and rng.random() < 0.35) else TOK_SEP
            if b3 == TOK_LBRACE:
                depth += 1

        ans1_idx = (x_val + depth) % 8
        ans1_tok = TOK_VALS[ans1_idx]

        # Sequence layout (16 tokens -> x = seq[:15], y = seq[1:16]):
        #  0: BOS
        #  1: v_a    2: =      3: val_x
        #  4: b1     5: v_b    6: ->     7: v_a
        #  8: b2     9: v_c   10: b3    11: ?
        # 12: v_c   13: ans1  14: b4    15: ans2 (final depth)
        # Wait: let's keep 2-hop binding explicit: v_c -> v_b at 9..11 would shift indices;
        # Let's pack tightly and unambiguously into 16 tokens:
        #  0: v_a   1: =    2: val_x  3: b1
        #  4: v_b   5: ->   6: v_a    7: b2
        #  8: v_c   9: ->  10: v_b   11: b3
        # 12: ?    13: v_c 14: ans1  15: ans2 (depth_after_b3)
        # Check: x[13]=v_c predicts y[13]=ans1; x[14]=ans1 predicts y[14]=val_{depth}!
        # Even cleaner: Query 1 at idx 13->14 (2-hop symbol + depth), Query 2 at idx 14->15 (exact depth).
        ans2_tok = TOK_VALS[depth % 8]
        seq = [
            v_a, TOK_ASSIGN, TOK_VALS[x_val], b1,
            v_b, TOK_ARROW, v_a, b2,
            v_c, TOK_ARROW, v_b, b3,
            TOK_QUERY, v_c, ans1_tok, ans2_tok,
        ]
        t_seq = tuple(seq)
        if t_seq in seen:
            continue
        seen.add(t_seq)
        seqs.append(seq)

    arr = np.asarray(seqs, dtype=np.int64)
    train_arr = arr[:n_train]
    val_arr = arr[n_train:]

    # Loss weights: supervise all next-token structure (0.2) + strong weight (3.0) on the 2 query answers
    pos_weights = np.full((seq_len - 1,), 0.2, dtype=np.float64)
    pos_weights[13] = 3.0  # multi-hop symbol + depth answer
    pos_weights[14] = 2.0  # exact bracket-depth answer
    query_mask = np.zeros((seq_len - 1,), dtype=bool)
    query_mask[13] = True
    query_mask[14] = True

    return {
        "train_x": train_arr[:, :-1],
        "train_y": train_arr[:, 1:],
        "val_x": val_arr[:, :-1],
        "val_y": val_arr[:, 1:],
        "pos_weights": pos_weights,
        "query_mask": query_mask,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Micro-Transformer Primitives with Exact Analytical Backprop
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _silu_fwd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sig = _sigmoid(x)
    return x * sig, sig


def _silu_bwd(dout: np.ndarray, x: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return dout * (sig * (1.0 + x * (1.0 - sig)))


def _rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    x_hat = x / rms
    return x_hat * gamma, (x_hat, rms)


def _rmsnorm_bwd(
    dout: np.ndarray,
    gamma: np.ndarray,
    cache: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    x_hat, rms = cache
    dgamma = np.sum(dout * x_hat, axis=(0, 1))
    dx_hat = dout * gamma
    mean_dot = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = (dx_hat - x_hat * mean_dot) / rms
    return dx, dgamma


def _ffn_fwd(
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    h1 = x @ w1 + b1
    a1, sig = _silu_fwd(h1)
    out = a1 @ w2 + b2
    return out, (x, h1, sig, a1)


def _ffn_bwd(
    dout: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, h1, sig, a1 = cache
    b_t = x.shape[0] * x.shape[1]
    dout_2d = dout.reshape(b_t, -1)
    a1_2d = a1.reshape(b_t, -1)
    dw2 = a1_2d.T @ dout_2d
    db2 = np.sum(dout_2d, axis=0)
    da1 = dout @ w2.T
    dh1 = _silu_bwd(da1, h1, sig)
    dh1_2d = dh1.reshape(b_t, -1)
    x_2d = x.reshape(b_t, -1)
    dw1 = x_2d.T @ dh1_2d
    db1 = np.sum(dh1_2d, axis=0)
    dx = dh1 @ w1.T
    return dx, dw1, db1, dw2, db2


def _causal_attn_fwd(
    x: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
    n_heads: int,
    window: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    bsz, seq_len, d_model = x.shape
    dh = d_model // n_heads
    scale = 1.0 / math.sqrt(dh)

    q = (x @ wq).reshape(bsz, seq_len, n_heads, dh).transpose(0, 2, 1, 3)
    k = (x @ wk).reshape(bsz, seq_len, n_heads, dh).transpose(0, 2, 1, 3)
    v = (x @ wv).reshape(bsz, seq_len, n_heads, dh).transpose(0, 2, 1, 3)

    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    i_idx = np.arange(seq_len)[:, None]
    j_idx = np.arange(seq_len)[None, :]
    invalid = j_idx > i_idx
    if window is not None:
        invalid = invalid | ((i_idx - j_idx) >= window)
    scores = np.where(invalid[None, None, :, :], -1e9, scores)
    scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores_shift)
    exp_s = np.where(invalid[None, None, :, :], 0.0, exp_s)
    probs = exp_s / (np.sum(exp_s, axis=-1, keepdims=True) + 1e-12)

    ctx = np.matmul(probs, v)  # (B, H, T, dh)
    ctx_flat = ctx.transpose(0, 2, 1, 3).reshape(bsz, seq_len, d_model)
    out = ctx_flat @ wo
    return out, {
        "x": x,
        "q": q,
        "k": k,
        "v": v,
        "probs": probs,
        "ctx_flat": ctx_flat,
        "scale": scale,
        "n_heads": n_heads,
    }


def _causal_attn_bwd(
    dout: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
    cache: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = cache["x"]
    q = cache["q"]
    k = cache["k"]
    v = cache["v"]
    probs = cache["probs"]
    ctx_flat = cache["ctx_flat"]
    scale = cache["scale"]
    n_heads = cache["n_heads"]
    bsz, seq_len, d_model = x.shape
    dh = d_model // n_heads
    bt = bsz * seq_len

    dwo = ctx_flat.reshape(bt, d_model).T @ dout.reshape(bt, d_model)
    dctx_flat = dout @ wo.T
    dctx = dctx_flat.reshape(bsz, seq_len, n_heads, dh).transpose(0, 2, 1, 3)

    dprobs = np.matmul(dctx, np.swapaxes(v, -1, -2))
    dv = np.matmul(np.swapaxes(probs, -1, -2), dctx)

    dot_p = np.sum(dprobs * probs, axis=-1, keepdims=True)
    dscores = probs * (dprobs - dot_p)

    dq = np.matmul(dscores, k) * scale
    dk = np.matmul(np.swapaxes(dscores, -1, -2), q) * scale

    dq_flat = dq.transpose(0, 2, 1, 3).reshape(bt, d_model)
    dk_flat = dk.transpose(0, 2, 1, 3).reshape(bt, d_model)
    dv_flat = dv.transpose(0, 2, 1, 3).reshape(bt, d_model)
    x_2d = x.reshape(bt, d_model)

    dwq = x_2d.T @ dq_flat
    dwk = x_2d.T @ dk_flat
    dwv = x_2d.T @ dv_flat
    dx = (dq_flat @ wq.T + dk_flat @ wk.T + dv_flat @ wv.T).reshape(bsz, seq_len, d_model)
    return dx, dwq, dwk, dwv, dwo


def _gdn_fwd(
    x: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wa: np.ndarray,
    ba: np.ndarray,
    wb: np.ndarray,
    bb: np.ndarray,
    wo: np.ndarray,
    n_heads: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Qwen3.8/4 Gated Delta Net forward recurrence with scalar-per-head forget gate."""
    bsz, seq_len, d_model = x.shape
    dh = d_model // n_heads
    eps = 1e-6

    q = (x @ wq).reshape(bsz, seq_len, n_heads, dh)
    k_raw = (x @ wk).reshape(bsz, seq_len, n_heads, dh)
    v = (x @ wv).reshape(bsz, seq_len, n_heads, dh)
    alpha = _sigmoid(x @ wa + ba)  # (B, T, H)
    beta = _sigmoid(x @ wb + bb)   # (B, T, H)

    k_norm = np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + eps)
    k = k_raw / k_norm

    s_states = np.zeros((bsz, seq_len + 1, n_heads, dh, dh), dtype=np.float64)
    s_dec_list = np.zeros((bsz, seq_len, n_heads, dh, dh), dtype=np.float64)
    err_list = np.zeros((bsz, seq_len, n_heads, dh), dtype=np.float64)
    o_list = np.zeros((bsz, seq_len, n_heads, dh), dtype=np.float64)

    for t in range(seq_len):
        s_prev = s_states[:, t]
        a_t = alpha[:, t, :, None, None]
        b_t = beta[:, t, :, None]
        k_t = k[:, t]
        v_t = v[:, t]
        q_t = q[:, t]

        s_dec = a_t * s_prev
        pred = np.einsum("bhij,bhj->bhi", s_dec, k_t)
        err = v_t - pred
        s_cur = s_dec + (b_t * err)[..., :, None] * k_t[..., None, :]
        o_t = np.einsum("bhij,bhj->bhi", s_cur, q_t)

        s_dec_list[:, t] = s_dec
        err_list[:, t] = err
        s_states[:, t + 1] = s_cur
        o_list[:, t] = o_t

    o_flat = o_list.reshape(bsz, seq_len, d_model)
    out = o_flat @ wo
    return out, {
        "x": x,
        "q": q,
        "k": k,
        "k_norm": k_norm,
        "v": v,
        "alpha": alpha,
        "beta": beta,
        "s_states": s_states,
        "s_dec_list": s_dec_list,
        "err_list": err_list,
        "o_flat": o_flat,
        "n_heads": n_heads,
    }


def _gdn_bwd(
    dout: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wa: np.ndarray,
    wb: np.ndarray,
    wo: np.ndarray,
    cache: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x = cache["x"]
    q = cache["q"]
    k = cache["k"]
    k_norm = cache["k_norm"]
    alpha = cache["alpha"]
    beta = cache["beta"]
    s_states = cache["s_states"]
    s_dec_list = cache["s_dec_list"]
    err_list = cache["err_list"]
    o_flat = cache["o_flat"]
    n_heads = cache["n_heads"]
    bsz, seq_len, d_model = x.shape
    dh = d_model // n_heads
    bt = bsz * seq_len

    dwo = o_flat.reshape(bt, d_model).T @ dout.reshape(bt, d_model)
    do_all = (dout @ wo.T).reshape(bsz, seq_len, n_heads, dh)

    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(q)
    dalpha = np.zeros_like(alpha)
    dbeta = np.zeros_like(beta)
    ds = np.zeros((bsz, n_heads, dh, dh), dtype=np.float64)

    for t in range(seq_len - 1, -1, -1):
        do_t = do_all[:, t]
        s_cur = s_states[:, t + 1]
        s_prev = s_states[:, t]
        s_dec = s_dec_list[:, t]
        err_t = err_list[:, t]
        k_t = k[:, t]
        q_t = q[:, t]
        a_t = alpha[:, t]
        b_t = beta[:, t]

        dq[:, t] = np.einsum("bhij,bhi->bhj", s_cur, do_t)
        ds = ds + do_t[..., :, None] * q_t[..., None, :]

        u_t = b_t[..., None] * err_t
        du_t = np.einsum("bhij,bhj->bhi", ds, k_t)
        dk_outer = np.einsum("bhij,bhi->bhj", ds, u_t)

        dbeta[:, t] = np.sum(du_t * err_t, axis=-1)
        derr_t = du_t * b_t[..., None]
        dv[:, t] = derr_t
        dpred_t = -derr_t

        ds_dec = ds + dpred_t[..., :, None] * k_t[..., None, :]
        dk[:, t] = dk_outer + np.einsum("bhij,bhi->bhj", s_dec, dpred_t)

        dalpha[:, t] = np.sum(ds_dec * s_prev, axis=(-2, -1))
        ds = ds_dec * a_t[..., None, None]

    dk_raw = (dk - k * np.sum(dk * k, axis=-1, keepdims=True)) / k_norm
    da_pre = (dalpha * alpha * (1.0 - alpha)).reshape(bt, n_heads)
    db_pre = (dbeta * beta * (1.0 - beta)).reshape(bt, n_heads)

    x_2d = x.reshape(bt, d_model)
    dq_2d = dq.reshape(bt, d_model)
    dk_2d = dk_raw.reshape(bt, d_model)
    dv_2d = dv.reshape(bt, d_model)

    grads = {
        "wq": x_2d.T @ dq_2d,
        "wk": x_2d.T @ dk_2d,
        "wv": x_2d.T @ dv_2d,
        "wa": x_2d.T @ da_pre,
        "ba": np.sum(da_pre, axis=0),
        "wb": x_2d.T @ db_pre,
        "bb": np.sum(db_pre, axis=0),
        "wo": dwo,
    }
    dx = (
        dq_2d @ wq.T
        + dk_2d @ wk.T
        + dv_2d @ wv.T
        + da_pre @ wa.T
        + db_pre @ wb.T
    ).reshape(bsz, seq_len, d_model)
    return dx, grads


def _kda_fwd(
    x: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wg: np.ndarray,
    bg: np.ndarray,
    wb: np.ndarray,
    bb: np.ndarray,
    wu: np.ndarray,
    bu: np.ndarray,
    wo: np.ndarray,
    n_heads: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Kimi-Linear-48B fine-grained channel-wise diagonal delta decay + output gate."""
    bsz, seq_len, d_model = x.shape
    dh = d_model // n_heads
    eps = 1e-6

    q = (x @ wq).reshape(bsz, seq_len, n_heads, dh)
    k_raw = (x @ wk).reshape(bsz, seq_len, n_heads, dh)
    v = (x @ wv).reshape(bsz, seq_len, n_heads, dh)
    gamma = _sigmoid(x @ wg + bg).reshape(bsz, seq_len, n_heads, dh)  # per-channel decay!
    beta = _sigmoid(x @ wb + bb)                                       # (B, T, H)
    out_gate = _sigmoid(x @ wu + bu).reshape(bsz, seq_len, n_heads, dh)

    k_norm = np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + eps)
    k = k_raw / k_norm

    s_states = np.zeros((bsz, seq_len + 1, n_heads, dh, dh), dtype=np.float64)
    s_dec_list = np.zeros((bsz, seq_len, n_heads, dh, dh), dtype=np.float64)
    err_list = np.zeros((bsz, seq_len, n_heads, dh), dtype=np.float64)
    o_raw_list = np.zeros((bsz, seq_len, n_heads, dh), dtype=np.float64)

    for t in range(seq_len):
        s_prev = s_states[:, t]
        g_t = gamma[:, t, :, :, None]  # channel-wise left diagonal decay
        b_t = beta[:, t, :, None]
        k_t = k[:, t]
        v_t = v[:, t]
        q_t = q[:, t]

        s_dec = g_t * s_prev
        pred = np.einsum("bhij,bhj->bhi", s_dec, k_t)
        err = v_t - pred
        s_cur = s_dec + (b_t * err)[..., :, None] * k_t[..., None, :]
        o_raw = np.einsum("bhij,bhj->bhi", s_cur, q_t)

        s_dec_list[:, t] = s_dec
        err_list[:, t] = err
        s_states[:, t + 1] = s_cur
        o_raw_list[:, t] = o_raw

    o_gated = out_gate * o_raw_list
    o_flat = o_gated.reshape(bsz, seq_len, d_model)
    out = o_flat @ wo
    return out, {
        "x": x,
        "q": q,
        "k": k,
        "k_norm": k_norm,
        "gamma": gamma,
        "beta": beta,
        "out_gate": out_gate,
        "s_states": s_states,
        "s_dec_list": s_dec_list,
        "err_list": err_list,
        "o_raw_list": o_raw_list,
        "o_flat": o_flat,
        "n_heads": n_heads,
    }


def _kda_bwd(
    dout: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wg: np.ndarray,
    wb: np.ndarray,
    wu: np.ndarray,
    wo: np.ndarray,
    cache: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x = cache["x"]
    q = cache["q"]
    k = cache["k"]
    k_norm = cache["k_norm"]
    gamma = cache["gamma"]
    beta = cache["beta"]
    out_gate = cache["out_gate"]
    s_states = cache["s_states"]
    s_dec_list = cache["s_dec_list"]
    err_list = cache["err_list"]
    o_raw_list = cache["o_raw_list"]
    o_flat = cache["o_flat"]
    n_heads = cache["n_heads"]
    bsz, seq_len, d_model = x.shape
    dh = d_model // n_heads
    bt = bsz * seq_len

    dwo = o_flat.reshape(bt, d_model).T @ dout.reshape(bt, d_model)
    do_gated = (dout @ wo.T).reshape(bsz, seq_len, n_heads, dh)
    d_out_gate = do_gated * o_raw_list
    do_all = do_gated * out_gate

    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(q)
    dgamma = np.zeros_like(gamma)
    dbeta = np.zeros_like(beta)
    ds = np.zeros((bsz, n_heads, dh, dh), dtype=np.float64)

    for t in range(seq_len - 1, -1, -1):
        do_t = do_all[:, t]
        s_cur = s_states[:, t + 1]
        s_prev = s_states[:, t]
        s_dec = s_dec_list[:, t]
        err_t = err_list[:, t]
        k_t = k[:, t]
        q_t = q[:, t]
        g_t = gamma[:, t]
        b_t = beta[:, t]

        dq[:, t] = np.einsum("bhij,bhi->bhj", s_cur, do_t)
        ds = ds + do_t[..., :, None] * q_t[..., None, :]

        u_t = b_t[..., None] * err_t
        du_t = np.einsum("bhij,bhj->bhi", ds, k_t)
        dk_outer = np.einsum("bhij,bhi->bhj", ds, u_t)

        dbeta[:, t] = np.sum(du_t * err_t, axis=-1)
        derr_t = du_t * b_t[..., None]
        dv[:, t] = derr_t
        dpred_t = -derr_t

        ds_dec = ds + dpred_t[..., :, None] * k_t[..., None, :]
        dk[:, t] = dk_outer + np.einsum("bhij,bhi->bhj", s_dec, dpred_t)

        dgamma[:, t] = np.sum(ds_dec * s_prev, axis=-1)
        ds = ds_dec * g_t[..., :, None]

    dk_raw = (dk - k * np.sum(dk * k, axis=-1, keepdims=True)) / k_norm
    dg_pre = (dgamma * gamma * (1.0 - gamma)).reshape(bt, d_model)
    db_pre = (dbeta * beta * (1.0 - beta)).reshape(bt, n_heads)
    du_pre = (d_out_gate * out_gate * (1.0 - out_gate)).reshape(bt, d_model)

    x_2d = x.reshape(bt, d_model)
    dq_2d = dq.reshape(bt, d_model)
    dk_2d = dk_raw.reshape(bt, d_model)
    dv_2d = dv.reshape(bt, d_model)

    grads = {
        "wq": x_2d.T @ dq_2d,
        "wk": x_2d.T @ dk_2d,
        "wv": x_2d.T @ dv_2d,
        "wg": x_2d.T @ dg_pre,
        "bg": np.sum(dg_pre, axis=0),
        "wb": x_2d.T @ db_pre,
        "bb": np.sum(db_pre, axis=0),
        "wu": x_2d.T @ du_pre,
        "bu": np.sum(du_pre, axis=0),
        "wo": dwo,
    }
    dx = (
        dq_2d @ wq.T
        + dk_2d @ wk.T
        + dv_2d @ wv.T
        + dg_pre @ wg.T
        + db_pre @ wb.T
        + du_pre @ wu.T
    ).reshape(bsz, seq_len, d_model)
    return dx, grads


class MicroTransformerModel:
    """Unified parameter-matched pure-NumPy Micro-Transformer supporting 4 CERE-ARCH motifs."""

    def __init__(
        self,
        motif: str,
        init_regime: str,
        d_model: int = 48,
        n_layers: int = 4,
        n_heads: int = 4,
        seq_len: int = 15,
        vocab_size: int = VOCAB_SIZE,
        mined_slopes: Mapping[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        if motif not in MOTIF_NAMES:
            raise ValueError(f"Unsupported motif: {motif!r}")
        if init_regime not in INIT_REGIMES:
            raise ValueError(f"Unsupported init_regime: {init_regime!r}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.motif = motif
        self.init_regime = init_regime
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.mined_slopes = dict(mined_slopes or DEFAULT_MINED_INIT_SLOPES)
        self.swa_window = 6

        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}
        self._init_parameters(rng)

    def _xavier_matrix(
        self,
        rng: np.random.Generator,
        fan_in: int,
        fan_out: int,
        depth_frac: float = 0.0,
        slope_key: str = "attention_and_norms",
        is_residual_out: bool = False,
    ) -> np.ndarray:
        base_var = 2.0 / float(fan_in + fan_out)
        if self.init_regime == "cere_opt_mined_depth_law":
            beta = float(self.mined_slopes.get(slope_key, 0.0))
            # Scale layer variance by exp(beta * depth_frac) where beta < 0 dampens deeper layers!
            var_scale = math.exp(beta * depth_frac)
            if is_residual_out:
                # Residual output projection additionally respects depth damping
                var_scale *= math.exp(0.5 * min(0.0, beta) * depth_frac)
            std = math.sqrt(base_var * var_scale)
        else:
            std = math.sqrt(base_var)
        return rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float64)

    def _matched_d_ff(self) -> int:
        """Select FFN hidden width per motif to match parameter budget within ~5% of standard_fixed_mha."""
        d = self.d_model
        base_dff = 2 * d
        if self.motif == "standard_fixed_mha":
            return base_dff
        if self.motif == "gdn_gated_delta_net":
            # Extra Wa, Wb (2 * d * H) is tiny -> slightly adjust d_ff
            return max(d, base_dff - self.n_heads)
        if self.motif == "kda_kimi_delta_attention":
            # Extra Wg, Wu (2 * d^2) per layer -> reduce d_ff by d to match budget closely!
            return max(d, base_dff - d)
        if self.motif == "looped_shared_swa":
            # 3 distinct blocks (prelude + shared loop core + coda) vs n_layers blocks:
            # Widen FFN so total parameter budget matches n_layers standard blocks!
            if self.n_layers <= 3:
                return base_dff
            extra_layers = self.n_layers - 3
            # Each extra standard layer has ~4*d^2 (attn) + 2*d*base_dff (ffn) = 8*d^2 params
            # Distribute across 3 blocks' FFNs (each +1 in d_ff adds 6*d params total)
            delta_dff = int(round((extra_layers * (4 * d * d + 2 * d * base_dff)) / max(1, 6 * d)))
            return base_dff + delta_dff
        return base_dff

    def _init_ffn_params(
        self,
        prefix: str,
        rng: np.random.Generator,
        d_ff: int,
        depth_frac: float,
    ) -> None:
        d = self.d_model
        self.params[f"{prefix}.norm2"] = np.ones((d,), dtype=np.float64)
        self.params[f"{prefix}.w1"] = self._xavier_matrix(
            rng, d, d_ff, depth_frac=depth_frac, slope_key="attention_and_norms"
        )
        self.params[f"{prefix}.b1"] = np.zeros((d_ff,), dtype=np.float64)
        self.params[f"{prefix}.w2"] = self._xavier_matrix(
            rng, d_ff, d, depth_frac=depth_frac, slope_key="attention_and_norms", is_residual_out=True
        )
        self.params[f"{prefix}.b2"] = np.zeros((d,), dtype=np.float64)

    def _init_attn_params(
        self,
        prefix: str,
        rng: np.random.Generator,
        depth_frac: float,
    ) -> None:
        d = self.d_model
        self.params[f"{prefix}.norm1"] = np.ones((d,), dtype=np.float64)
        for name in ("wq", "wk", "wv"):
            self.params[f"{prefix}.{name}"] = self._xavier_matrix(
                rng, d, d, depth_frac=depth_frac, slope_key="attention_and_norms"
            )
        self.params[f"{prefix}.wo"] = self._xavier_matrix(
            rng, d, d, depth_frac=depth_frac, slope_key="attention_and_norms", is_residual_out=True
        )

    def _init_parameters(self, rng: np.random.Generator) -> None:
        d = self.d_model
        h = self.n_heads
        d_ff = self._matched_d_ff()
        self.d_ff = d_ff

        # Embeddings & LM head
        self.params["tok_emb"] = rng.normal(0.0, 1.0 / math.sqrt(d), size=(self.vocab_size, d))
        self.params["pos_emb"] = rng.normal(0.0, 0.5 / math.sqrt(d), size=(self.seq_len, d))
        self.params["final_norm"] = np.ones((d,), dtype=np.float64)
        self.params["lm_head"] = self._xavier_matrix(rng, d, self.vocab_size, depth_frac=0.0)

        if self.motif == "standard_fixed_mha":
            for l_idx in range(self.n_layers):
                df = (l_idx + 1) / float(self.n_layers)
                self._init_attn_params(f"L{l_idx}", rng, df)
                self._init_ffn_params(f"L{l_idx}", rng, d_ff, df)

        elif self.motif == "looped_shared_swa":
            # Prelude + weight-tied shared SWA loop core (executed n_layers times) + coda
            self._init_attn_params("prelude", rng, 1.0 / float(self.n_layers + 2))
            self._init_ffn_params("prelude", rng, d_ff, 1.0 / float(self.n_layers + 2))

            self._init_attn_params("loop", rng, 0.5)
            self._init_ffn_params("loop", rng, d_ff, 0.5)
            # Learned per-step residual gate and step embedding
            self.params["loop.w_gate"] = self._xavier_matrix(
                rng, d, d, depth_frac=0.5, slope_key="moe_router"
            )
            self.params["loop.b_gate"] = np.full((self.n_layers, d), 0.5, dtype=np.float64)
            self.params["loop.step_emb"] = rng.normal(
                0.0, 0.1 / math.sqrt(d), size=(self.n_layers, d)
            )

            self._init_attn_params("coda", rng, 1.0)
            self._init_ffn_params("coda", rng, d_ff, 1.0)

        elif self.motif == "gdn_gated_delta_net":
            for l_idx in range(self.n_layers):
                df = (l_idx + 1) / float(self.n_layers)
                p = f"L{l_idx}"
                self.params[f"{p}.norm1"] = np.ones((d,), dtype=np.float64)
                for name in ("wq", "wk", "wv"):
                    self.params[f"{p}.{name}"] = self._xavier_matrix(
                        rng, d, d, depth_frac=df, slope_key="linear_recurrent_attention"
                    )
                self.params[f"{p}.wa"] = self._xavier_matrix(
                    rng, d, h, depth_frac=df, slope_key="moe_router"
                )
                self.params[f"{p}.ba"] = np.full((h,), 1.5, dtype=np.float64)
                self.params[f"{p}.wb"] = self._xavier_matrix(
                    rng, d, h, depth_frac=df, slope_key="moe_router"
                )
                self.params[f"{p}.bb"] = np.full((h,), -0.5, dtype=np.float64)
                self.params[f"{p}.wo"] = self._xavier_matrix(
                    rng, d, d, depth_frac=df, slope_key="attention_and_norms", is_residual_out=True
                )
                self._init_ffn_params(p, rng, d_ff, df)

        elif self.motif == "kda_kimi_delta_attention":
            for l_idx in range(self.n_layers):
                df = (l_idx + 1) / float(self.n_layers)
                p = f"L{l_idx}"
                self.params[f"{p}.norm1"] = np.ones((d,), dtype=np.float64)
                for name in ("wq", "wk", "wv"):
                    self.params[f"{p}.{name}"] = self._xavier_matrix(
                        rng, d, d, depth_frac=df, slope_key="linear_recurrent_attention"
                    )
                self.params[f"{p}.wg"] = self._xavier_matrix(
                    rng, d, d, depth_frac=df, slope_key="moe_router"
                )
                self.params[f"{p}.bg"] = np.full((d,), 1.5, dtype=np.float64)
                self.params[f"{p}.wb"] = self._xavier_matrix(
                    rng, d, h, depth_frac=df, slope_key="moe_router"
                )
                self.params[f"{p}.bb"] = np.full((h,), -0.5, dtype=np.float64)
                self.params[f"{p}.wu"] = self._xavier_matrix(
                    rng, d, d, depth_frac=df, slope_key="moe_router"
                )
                self.params[f"{p}.bu"] = np.full((d,), 0.5, dtype=np.float64)
                self.params[f"{p}.wo"] = self._xavier_matrix(
                    rng, d, d, depth_frac=df, slope_key="attention_and_norms", is_residual_out=True
                )
                self._init_ffn_params(p, rng, d_ff, df)

    @property
    def param_count(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def _run_attn_block_fwd(
        self, h: np.ndarray, prefix: str, window: int | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        n1, c_n1 = _rmsnorm_fwd(h, self.params[f"{prefix}.norm1"])
        a_out, c_a = _causal_attn_fwd(
            n1,
            self.params[f"{prefix}.wq"],
            self.params[f"{prefix}.wk"],
            self.params[f"{prefix}.wv"],
            self.params[f"{prefix}.wo"],
            self.n_heads,
            window=window,
        )
        h1 = h + a_out
        n2, c_n2 = _rmsnorm_fwd(h1, self.params[f"{prefix}.norm2"])
        f_out, c_f = _ffn_fwd(
            n2,
            self.params[f"{prefix}.w1"],
            self.params[f"{prefix}.b1"],
            self.params[f"{prefix}.w2"],
            self.params[f"{prefix}.b2"],
        )
        return h1 + f_out, {"c_n1": c_n1, "c_a": c_a, "c_n2": c_n2, "c_f": c_f}

    def _run_attn_block_bwd(
        self,
        dh: np.ndarray,
        prefix: str,
        cache: dict[str, Any],
        grads: dict[str, np.ndarray],
    ) -> np.ndarray:
        df_in, dw1, db1, dw2, db2 = _ffn_bwd(
            dh, self.params[f"{prefix}.w1"], self.params[f"{prefix}.w2"], cache["c_f"]
        )
        grads[f"{prefix}.w1"] += dw1
        grads[f"{prefix}.b1"] += db1
        grads[f"{prefix}.w2"] += dw2
        grads[f"{prefix}.b2"] += db2

        dn2, dg2 = _rmsnorm_bwd(df_in, self.params[f"{prefix}.norm2"], cache["c_n2"])
        grads[f"{prefix}.norm2"] += dg2
        dh1 = dh + dn2

        da_in, dwq, dwk, dwv, dwo = _causal_attn_bwd(
            dh1,
            self.params[f"{prefix}.wq"],
            self.params[f"{prefix}.wk"],
            self.params[f"{prefix}.wv"],
            self.params[f"{prefix}.wo"],
            cache["c_a"],
        )
        grads[f"{prefix}.wq"] += dwq
        grads[f"{prefix}.wk"] += dwk
        grads[f"{prefix}.wv"] += dwv
        grads[f"{prefix}.wo"] += dwo

        dn1, dg1 = _rmsnorm_bwd(da_in, self.params[f"{prefix}.norm1"], cache["c_n1"])
        grads[f"{prefix}.norm1"] += dg1
        return dh1 + dn1

    def forward_and_loss(
        self,
        x_tok: np.ndarray,
        y_tok: np.ndarray,
        pos_weights: np.ndarray,
        query_mask: np.ndarray,
        need_grads: bool = True,
    ) -> tuple[float, float, dict[str, np.ndarray] | None]:
        """Exact forward pass, weighted cross-entropy loss, query exact-match accuracy, and analytic grads."""
        bsz, seq_len = x_tok.shape
        h = self.params["tok_emb"][x_tok] + self.params["pos_emb"][None, :seq_len, :]
        caches: list[Any] = []

        if self.motif == "standard_fixed_mha":
            for l_idx in range(self.n_layers):
                h, c = self._run_attn_block_fwd(h, f"L{l_idx}", window=None)
                caches.append(c)

        elif self.motif == "looped_shared_swa":
            h, c_pre = self._run_attn_block_fwd(h, "prelude", window=None)
            loop_caches: list[dict[str, Any]] = []
            for s in range(self.n_layers):
                h_in = h + self.params["loop.step_emb"][s][None, None, :]
                h_prop, c_step = self._run_attn_block_fwd(h_in, "loop", window=self.swa_window)
                delta = h_prop - h_in
                gate = _sigmoid(h @ self.params["loop.w_gate"] + self.params["loop.b_gate"][s])
                loop_caches.append({"h_prev": h, "c_step": c_step, "delta": delta, "gate": gate})
                h = h + gate * delta
            h, c_coda = self._run_attn_block_fwd(h, "coda", window=None)
            caches = [c_pre, loop_caches, c_coda]

        elif self.motif == "gdn_gated_delta_net":
            for l_idx in range(self.n_layers):
                p = f"L{l_idx}"
                n1, c_n1 = _rmsnorm_fwd(h, self.params[f"{p}.norm1"])
                g_out, c_g = _gdn_fwd(
                    n1,
                    self.params[f"{p}.wq"],
                    self.params[f"{p}.wk"],
                    self.params[f"{p}.wv"],
                    self.params[f"{p}.wa"],
                    self.params[f"{p}.ba"],
                    self.params[f"{p}.wb"],
                    self.params[f"{p}.bb"],
                    self.params[f"{p}.wo"],
                    self.n_heads,
                )
                h1 = h + g_out
                n2, c_n2 = _rmsnorm_fwd(h1, self.params[f"{p}.norm2"])
                f_out, c_f = _ffn_fwd(
                    n2,
                    self.params[f"{p}.w1"],
                    self.params[f"{p}.b1"],
                    self.params[f"{p}.w2"],
                    self.params[f"{p}.b2"],
                )
                h = h1 + f_out
                caches.append({"c_n1": c_n1, "c_g": c_g, "c_n2": c_n2, "c_f": c_f})

        elif self.motif == "kda_kimi_delta_attention":
            for l_idx in range(self.n_layers):
                p = f"L{l_idx}"
                n1, c_n1 = _rmsnorm_fwd(h, self.params[f"{p}.norm1"])
                k_out, c_k = _kda_fwd(
                    n1,
                    self.params[f"{p}.wq"],
                    self.params[f"{p}.wk"],
                    self.params[f"{p}.wv"],
                    self.params[f"{p}.wg"],
                    self.params[f"{p}.bg"],
                    self.params[f"{p}.wb"],
                    self.params[f"{p}.bb"],
                    self.params[f"{p}.wu"],
                    self.params[f"{p}.bu"],
                    self.params[f"{p}.wo"],
                    self.n_heads,
                )
                h1 = h + k_out
                n2, c_n2 = _rmsnorm_fwd(h1, self.params[f"{p}.norm2"])
                f_out, c_f = _ffn_fwd(
                    n2,
                    self.params[f"{p}.w1"],
                    self.params[f"{p}.b1"],
                    self.params[f"{p}.w2"],
                    self.params[f"{p}.b2"],
                )
                h = h1 + f_out
                caches.append({"c_n1": c_n1, "c_k": c_k, "c_n2": c_n2, "c_f": c_f})

        h_norm, c_fnorm = _rmsnorm_fwd(h, self.params["final_norm"])
        logits = h_norm @ self.params["lm_head"]  # (B, T, V)
        logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits_shift)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        b_idx = np.arange(bsz)[:, None]
        t_idx = np.arange(seq_len)[None, :]
        target_probs = np.clip(probs[b_idx, t_idx, y_tok], 1e-12, 1.0)
        per_pos_loss = -np.log(target_probs)
        w = pos_weights[None, :seq_len]
        w_sum = float(bsz * np.sum(pos_weights[:seq_len]))
        loss = float(np.sum(per_pos_loss * w) / w_sum)

        preds = np.argmax(logits, axis=-1)
        q_correct = (preds[:, query_mask[:seq_len]] == y_tok[:, query_mask[:seq_len]])
        exact_match_acc = float(np.mean(q_correct))

        if not need_grads:
            return loss, exact_match_acc, None

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        dlogits = probs.copy()
        dlogits[b_idx, t_idx, y_tok] -= 1.0
        dlogits *= (w / w_sum)[..., None]

        bt = bsz * seq_len
        grads["lm_head"] += h_norm.reshape(bt, self.d_model).T @ dlogits.reshape(bt, self.vocab_size)
        dh_norm = dlogits @ self.params["lm_head"].T
        dh, dg_fnorm = _rmsnorm_bwd(dh_norm, self.params["final_norm"], c_fnorm)
        grads["final_norm"] += dg_fnorm

        if self.motif == "standard_fixed_mha":
            for l_idx in range(self.n_layers - 1, -1, -1):
                dh = self._run_attn_block_bwd(dh, f"L{l_idx}", caches[l_idx], grads)

        elif self.motif == "looped_shared_swa":
            c_pre, loop_caches, c_coda = caches
            dh = self._run_attn_block_bwd(dh, "coda", c_coda, grads)
            for s in range(self.n_layers - 1, -1, -1):
                lc = loop_caches[s]
                gate = lc["gate"]
                delta = lc["delta"]
                h_prev = lc["h_prev"]
                # h_next = h_prev + gate * (h_prop - h_in)
                ddelta = dh * gate
                dgate_pre = dh * delta * gate * (1.0 - gate)
                grads["loop.w_gate"] += h_prev.reshape(bt, self.d_model).T @ dgate_pre.reshape(bt, self.d_model)
                grads["loop.b_gate"][s] += np.sum(dgate_pre, axis=(0, 1))
                dh_from_gate = dgate_pre @ self.params["loop.w_gate"].T
                # Backprop through loop block: d(h_prop) = ddelta, subtract direct skip on h_in
                dh_in = self._run_attn_block_bwd(ddelta, "loop", lc["c_step"], grads) - ddelta
                grads["loop.step_emb"][s] += np.sum(dh_in, axis=(0, 1))
                dh = dh + dh_from_gate + dh_in
            dh = self._run_attn_block_bwd(dh, "prelude", c_pre, grads)

        elif self.motif == "gdn_gated_delta_net":
            for l_idx in range(self.n_layers - 1, -1, -1):
                p = f"L{l_idx}"
                c = caches[l_idx]
                df_in, dw1, db1, dw2, db2 = _ffn_bwd(
                    dh, self.params[f"{p}.w1"], self.params[f"{p}.w2"], c["c_f"]
                )
                grads[f"{p}.w1"] += dw1
                grads[f"{p}.b1"] += db1
                grads[f"{p}.w2"] += dw2
                grads[f"{p}.b2"] += db2
                dn2, dg2 = _rmsnorm_bwd(df_in, self.params[f"{p}.norm2"], c["c_n2"])
                grads[f"{p}.norm2"] += dg2
                dh1 = dh + dn2
                dg_in, g_grads = _gdn_bwd(
                    dh1,
                    self.params[f"{p}.wq"],
                    self.params[f"{p}.wk"],
                    self.params[f"{p}.wv"],
                    self.params[f"{p}.wa"],
                    self.params[f"{p}.wb"],
                    self.params[f"{p}.wo"],
                    c["c_g"],
                )
                for gk, gv in g_grads.items():
                    grads[f"{p}.{gk}"] += gv
                dn1, dg1 = _rmsnorm_bwd(dg_in, self.params[f"{p}.norm1"], c["c_n1"])
                grads[f"{p}.norm1"] += dg1
                dh = dh1 + dn1

        elif self.motif == "kda_kimi_delta_attention":
            for l_idx in range(self.n_layers - 1, -1, -1):
                p = f"L{l_idx}"
                c = caches[l_idx]
                df_in, dw1, db1, dw2, db2 = _ffn_bwd(
                    dh, self.params[f"{p}.w1"], self.params[f"{p}.w2"], c["c_f"]
                )
                grads[f"{p}.w1"] += dw1
                grads[f"{p}.b1"] += db1
                grads[f"{p}.w2"] += dw2
                grads[f"{p}.b2"] += db2
                dn2, dg2 = _rmsnorm_bwd(df_in, self.params[f"{p}.norm2"], c["c_n2"])
                grads[f"{p}.norm2"] += dg2
                dh1 = dh + dn2
                dk_in, k_grads = _kda_bwd(
                    dh1,
                    self.params[f"{p}.wq"],
                    self.params[f"{p}.wk"],
                    self.params[f"{p}.wv"],
                    self.params[f"{p}.wg"],
                    self.params[f"{p}.wb"],
                    self.params[f"{p}.wu"],
                    self.params[f"{p}.wo"],
                    c["c_k"],
                )
                for gk, gv in k_grads.items():
                    grads[f"{p}.{gk}"] += gv
                dn1, dg1 = _rmsnorm_bwd(dk_in, self.params[f"{p}.norm1"], c["c_n1"])
                grads[f"{p}.norm1"] += dg1
                dh = dh1 + dn1

        grads["pos_emb"][:seq_len] += np.sum(dh, axis=0)
        np.add.at(grads["tok_emb"], x_tok, dh)
        return loss, exact_match_acc, grads


class CereMicroLabRunner:
    """Upgrade #6: Empirical Micro-Lab evaluating 4 CERE-ARCH motifs x 2 CERE-OPT init regimes."""

    def __init__(
        self,
        nas_dir: Path | None = DEFAULT_NAS_DIR,
        d_model: int = 48,
        n_layers: int = 4,
        n_heads: int = 4,
        steps: int = 80,
        batch_size: int = 32,
        lr: float = 8e-3,
        weight_decay: float = 1e-2,
        seed: int = 42,
        loss_threshold: float = 1.6,
        max_stable_grad_norm: float = 50.0,
    ) -> None:
        self.nas_dir = nas_dir
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.steps = int(steps)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.loss_threshold = float(loss_threshold)
        self.max_stable_grad_norm = float(max_stable_grad_norm)

    def _train_single(
        self,
        motif: str,
        init_regime: str,
        dataset: Mapping[str, np.ndarray],
        mined_slopes: Mapping[str, float],
    ) -> dict[str, Any]:
        train_x = dataset["train_x"]
        train_y = dataset["train_y"]
        val_x = dataset["val_x"]
        val_y = dataset["val_y"]
        pos_w = dataset["pos_weights"]
        q_mask = dataset["query_mask"]

        model = MicroTransformerModel(
            motif=motif,
            init_regime=init_regime,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            seq_len=int(train_x.shape[1]),
            mined_slopes=mined_slopes,
            seed=self.seed,
        )

        # AdamW state
        m_state = {k: np.zeros_like(v) for k, v in model.params.items()}
        v_state = {k: np.zeros_like(v) for k, v in model.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        init_val_loss, init_val_acc, _ = model.forward_and_loss(
            val_x, val_y, pos_w, q_mask, need_grads=False
        )
        init_train_loss, _, _ = model.forward_and_loss(
            train_x[: self.batch_size], train_y[: self.batch_size], pos_w, q_mask, need_grads=False
        )

        rng_batch = np.random.default_rng(self.seed + 1009)
        n_train = train_x.shape[0]
        seq_len = train_x.shape[1]
        tokens_processed = 0

        all_finite = True
        max_grad_norm = 0.0
        final_grad_norm = 0.0
        steps_to_threshold: int | None = None
        loss_curve: list[dict[str, Any]] = []
        last_train_loss = init_train_loss

        t0 = time.perf_counter()
        warmup = max(4, self.steps // 10)
        for step in range(1, self.steps + 1):
            idx = rng_batch.integers(0, n_train, size=min(self.batch_size, n_train))
            bx = train_x[idx]
            by = train_y[idx]
            loss, _, grads = model.forward_and_loss(bx, by, pos_w, q_mask, need_grads=True)
            assert grads is not None
            tokens_processed += int(bx.shape[0] * seq_len)
            last_train_loss = loss

            if not math.isfinite(loss):
                all_finite = False
                break

            sq_norm = 0.0
            for g in grads.values():
                if not np.all(np.isfinite(g)):
                    all_finite = False
                    break
                sq_norm += float(np.sum(g * g))
            if not all_finite:
                break

            grad_norm = math.sqrt(sq_norm)
            max_grad_norm = max(max_grad_norm, grad_norm)
            final_grad_norm = grad_norm

            # Clip at 5.0 to stabilize optimization while tracking true raw max_grad_norm
            clip_coef = min(1.0, 5.0 / (grad_norm + 1e-12))

            if step <= warmup:
                step_lr = self.lr * (step / float(warmup))
            else:
                prog = (step - warmup) / float(max(1, self.steps - warmup))
                step_lr = self.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))

            b1_corr = 1.0 - (beta1 ** step)
            b2_corr = 1.0 - (beta2 ** step)

            for name, p in model.params.items():
                g = grads[name] * clip_coef
                m = beta1 * m_state[name] + (1.0 - beta1) * g
                v = beta2 * v_state[name] + (1.0 - beta2) * (g * g)
                m_state[name] = m
                v_state[name] = v
                m_hat = m / b1_corr
                v_hat = v / b2_corr
                if p.ndim >= 2:
                    p *= 1.0 - step_lr * self.weight_decay
                p -= step_lr * (m_hat / (np.sqrt(v_hat) + eps))

            if steps_to_threshold is None and loss <= self.loss_threshold:
                steps_to_threshold = step

            if step == 1 or step == self.steps or step % max(1, self.steps // 8) == 0:
                loss_curve.append({"step": step, "train_loss": _round6(loss), "grad_norm": _round6(grad_norm)})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        final_val_loss, final_val_acc, _ = model.forward_and_loss(
            val_x, val_y, pos_w, q_mask, need_grads=False
        )
        if not math.isfinite(final_val_loss):
            all_finite = False

        tok_per_sec = float(tokens_processed / max(1e-6, elapsed_ms / 1000.0))

        return {
            "motif": motif,
            "init_regime": init_regime,
            "param_count": model.param_count,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "d_ff": model.d_ff,
            "steps": self.steps,
            "initial_train_loss": _round6(init_train_loss),
            "final_train_loss": _round6(last_train_loss),
            "initial_val_loss": _round6(init_val_loss),
            "final_val_loss": _round6(final_val_loss),
            "val_loss_reduction": _round6(init_val_loss - final_val_loss),
            "initial_val_exact_match_acc": _round6(init_val_acc),
            "val_exact_match_accuracy": _round6(final_val_acc),
            "steps_to_threshold": steps_to_threshold,
            "max_grad_norm": _round6(max_grad_norm),
            "final_grad_norm": _round6(final_grad_norm),
            "all_gradients_finite": bool(all_finite),
            "wall_clock_ms": _round6(elapsed_ms),
            "effective_tok_per_sec": _round6(tok_per_sec),
            "loss_curve": loss_curve,
        }

    def run_ablation(self) -> dict[str, Any]:
        """Run full 4-motif x 2-init-regime ablation and issue fail-closed promotion verdicts."""
        init_laws = load_mined_init_scaling_laws(self.nas_dir)
        dataset = generate_multihop_symbol_depth_dataset(
            n_train=192, n_val=64, seq_len=16, seed=self.seed
        )

        runs: list[dict[str, Any]] = []
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for motif in MOTIF_NAMES:
            for init_regime in INIT_REGIMES:
                res = self._train_single(
                    motif=motif,
                    init_regime=init_regime,
                    dataset=dataset,
                    mined_slopes=init_laws["slopes"],
                )
                runs.append(res)
                by_key[(motif, init_regime)] = res

        baseline_ref = by_key[("standard_fixed_mha", "baseline_xavier")]
        base_val_loss = float(baseline_ref["final_val_loss"])
        base_params = int(baseline_ref["param_count"])

        # Issue fail-closed PROMOTE_TO_CERE_ARCH_OPT vs REJECT verdicts
        promoted: list[dict[str, Any]] = []
        for row in runs:
            reasons: list[str] = []
            finite_ok = bool(row["all_gradients_finite"])
            stable_ok = finite_ok and float(row["max_grad_norm"]) <= self.max_stable_grad_norm
            learned_ok = float(row["final_val_loss"]) < float(row["initial_val_loss"])
            beats_baseline = float(row["final_val_loss"]) < base_val_loss

            if not finite_ok:
                reasons.append("non_finite_gradients_or_loss")
            if not stable_ok:
                reasons.append(f"max_grad_norm={row['max_grad_norm']}>{self.max_stable_grad_norm}")
            if not learned_ok:
                reasons.append("val_loss_did_not_decrease")
            if not beats_baseline:
                reasons.append(
                    f"final_val_loss={row['final_val_loss']}>=baseline({base_val_loss})"
                )

            if finite_ok and stable_ok and learned_ok and beats_baseline:
                verdict = "PROMOTE_TO_CERE_ARCH_OPT"
                promoted.append(row)
            else:
                verdict = "REJECT"

            row["delta_val_loss_vs_baseline"] = _round6(float(row["final_val_loss"]) - base_val_loss)
            row["param_ratio_vs_baseline"] = _round6(float(row["param_count"]) / max(1, base_params))
            row["verdict"] = verdict
            row["rejection_reasons"] = reasons

        # Per-motif init-law head-to-head comparison
        init_law_comparisons: list[dict[str, Any]] = []
        for motif in MOTIF_NAMES:
            xav = by_key[(motif, "baseline_xavier")]
            opt = by_key[(motif, "cere_opt_mined_depth_law")]
            delta = float(opt["final_val_loss"]) - float(xav["final_val_loss"])
            opt_stable = bool(opt["all_gradients_finite"]) and float(opt["max_grad_norm"]) <= self.max_stable_grad_norm
            init_verdict = (
                "PROMOTE_TO_CERE_ARCH_OPT"
                if (opt_stable and delta < 0.0)
                else "REJECT"
            )
            init_law_comparisons.append(
                {
                    "motif": motif,
                    "baseline_xavier_val_loss": xav["final_val_loss"],
                    "cere_opt_val_loss": opt["final_val_loss"],
                    "delta_val_loss": _round6(delta),
                    "baseline_xavier_acc": xav["val_exact_match_accuracy"],
                    "cere_opt_acc": opt["val_exact_match_accuracy"],
                    "cere_opt_max_grad_norm": opt["max_grad_norm"],
                    "init_law_verdict": init_verdict,
                }
            )

        best_overall = min(
            [r for r in runs if r["all_gradients_finite"]],
            key=lambda r: (float(r["final_val_loss"]), -float(r["val_exact_match_accuracy"])),
            default=baseline_ref,
        )

        return {
            "schema": SCHEMA_MICROLAB_ABLATION,
            "generated_at_et": et_now_iso(),
            "generated_at_human_et": et_now_human(),
            "benchmark": {
                "name": "Multi-Hop Code-Symbol Induction & Bracket-Depth Benchmark",
                "vocab_size": VOCAB_SIZE,
                "seq_len": 16,
                "train_sequences": 192,
                "val_sequences": 64,
                "seed": self.seed,
            },
            "config": {
                "d_model": self.d_model,
                "n_layers": self.n_layers,
                "n_heads": self.n_heads,
                "steps": self.steps,
                "batch_size": self.batch_size,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "max_stable_grad_norm": self.max_stable_grad_norm,
            },
            "empirical_init_laws": init_laws,
            "baseline_reference": {
                "motif": "standard_fixed_mha",
                "init_regime": "baseline_xavier",
                "param_count": base_params,
                "final_val_loss": baseline_ref["final_val_loss"],
                "val_exact_match_accuracy": baseline_ref["val_exact_match_accuracy"],
            },
            "runs": runs,
            "init_law_comparisons": init_law_comparisons,
            "promoted_candidates": [
                {
                    "motif": r["motif"],
                    "init_regime": r["init_regime"],
                    "final_val_loss": r["final_val_loss"],
                    "delta_val_loss_vs_baseline": r["delta_val_loss_vs_baseline"],
                    "val_exact_match_accuracy": r["val_exact_match_accuracy"],
                    "verdict": r["verdict"],
                }
                for r in sorted(promoted, key=lambda x: float(x["final_val_loss"]))
            ],
            "winner": {
                "motif": best_overall["motif"],
                "init_regime": best_overall["init_regime"],
                "final_val_loss": best_overall["final_val_loss"],
                "val_exact_match_accuracy": best_overall["val_exact_match_accuracy"],
                "verdict": best_overall["verdict"],
            },
        }


# ---------------------------------------------------------------------------
# Markdown Report Generator (Strictly Eastern Time ET, ZERO UTC Strings!)
# ---------------------------------------------------------------------------


def render_composition_and_microlab_report(
    composition_audit: Mapping[str, Any],
    microlab_ablation: Mapping[str, Any],
) -> str:
    """Render a clean Markdown report in Eastern Time with strictly zero ``UTC`` strings."""
    now_et = et_now_human()
    lines: list[str] = [
        "# CERE RSI Research Upgrades #5 & #6: EditSwap Composition & Empirical Micro-Lab Report",
        "",
        f"- **Generated (Eastern Time):** {now_et}",
        f"- **Upgrade #5 Schema:** `{composition_audit.get('schema')}`",
        f"- **Upgrade #6 Schema:** `{microlab_ablation.get('schema')}`",
        "",
        "---",
        "",
        "## Upgrade #5 — EditSwap Multi-Asset Composition, Interference Matrix & LOO/Shapley Pruning",
        "",
    ]

    assets = composition_audit.get("assets", [])
    loo = composition_audit.get("loo_and_shapley", {})
    interf = composition_audit.get("pairwise_interference", {})
    cons = composition_audit.get("svd_consolidation", {})
    dyn = composition_audit.get("cere_math_dynamics_anchor", {})

    lines.extend(
        [
            f"- **Assets Loaded:** {len(assets)}",
            f"- **Refusal Subspace Source:** `{composition_audit.get('refusal_subspace_source')}` (rank={composition_audit.get('refusal_subspace_rank')})",
            f"- **Full Stack Score:** `{loo.get('full_stack_score')}` | **Shapley Exact:** `{loo.get('exact_shapley')}` | **Efficiency Error:** `{loo.get('shapley_efficiency_error')}`",
            f"- **Interference Stack Safe:** `{interf.get('stack_safe')}` (max Frobenius overlap=`{interf.get('max_frobenius_overlap')}`, max principal cosine=`{interf.get('max_principal_cosine_overall')}`)",
            f"- **Decisions:** `KEEP={loo.get('counts', {}).get('KEEP', 0)}`, `CONSOLIDATE={loo.get('counts', {}).get('CONSOLIDATE', 0)}`, `PRUNE={loo.get('counts', {}).get('PRUNE', 0)}`",
            f"- **cere-math dynamics Anchor:** available=`{dyn.get('available')}` model=`{dyn.get('model_id', 'n/a')}`",
            "",
            "### Asset LOO & Exact Shapley Attribution",
            "",
            "| Asset ID | Kind | Eff. Rank | Refusal Leakage | LOO Delta | Shapley Value | Max Overlap | Decision |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )

    asset_meta = {a["asset_id"]: a for a in assets}
    for row in loo.get("per_asset", []):
        am = asset_meta.get(row["asset_id"], {})
        lines.append(
            f"| `{row['asset_id']}` | `{am.get('asset_kind', '?')}` | {am.get('effective_rank', 0)} | "
            f"`{row['refusal_leakage']:.2e}` | `{row['loo_delta']}` | `{row['shapley_value']}` | "
            f"`{row['max_pairwise_overlap']}` | **{row['decision']}** |"
        )

    pairs = interf.get("pairs", [])
    if pairs:
        lines.extend(
            [
                "",
                "### Pairwise Subspace Interference Matrix",
                "",
                "| Adapter A | Adapter B | Frob Overlap | Max Principal Cos | cos(theta_max) | Chordal Dist | Norm Ratio | Destructive |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for p in pairs:
            lines.append(
                f"| `{p['adapter_a']}` | `{p['adapter_b']}` | `{p['frobenius_overlap']}` | "
                f"`{p['max_principal_cosine']}` | `{p['cos_theta_max']}` | "
                f"`{p['grassmannian_chordal_distance']}` | `{p['norm_ratio']}` | `{p['destructive_interference']}` |"
            )

    lines.extend(
        [
            "",
            "### Rank-Bounded SVD Consolidation & Refusal Subspace Projection",
            "",
            f"- **Consolidated Assets:** `{cons.get('consolidated_asset_ids', [])}`",
            f"- **Rank Compression:** `{cons.get('pre_consolidation_total_rank')} -> {cons.get('consolidated_rank')}` (compression ratio=`{cons.get('compression_ratio')}x`, cap=`{cons.get('max_rank')}`)",
            f"- **Energy Retained:** `{cons.get('energy_retained')}`",
            f"- **Refusal Leakage:** pre=`{cons.get('pre_projection_refusal_leakage', 0.0):.2e}` -> post=`{cons.get('post_projection_refusal_leakage', 0.0):.2e}` (certified `< 1e-6`: **{cons.get('refusal_projection_certified')}**)",
            "",
            "---",
            "",
            "## Upgrade #6 — Empirical Micro-Lab: CERE-ARCH Motifs x CERE-OPT Mined Init Laws",
            "",
        ]
    )

    laws = microlab_ablation.get("empirical_init_laws", {})
    slopes = laws.get("slopes", {})
    winner = microlab_ablation.get("winner", {})
    cfg = microlab_ablation.get("config", {})
    lines.extend(
        [
            f"- **Benchmark:** {microlab_ablation.get('benchmark', {}).get('name')}",
            f"- **Model Config:** `d_model={cfg.get('d_model')}`, `n_layers={cfg.get('n_layers')}`, `n_heads={cfg.get('n_heads')}`, `steps={cfg.get('steps')}`",
            f"- **Empirical Init-Law Source:** `{laws.get('source')}` (`attention_and_norms={slopes.get('attention_and_norms')}`, `linear_recurrent_attention={slopes.get('linear_recurrent_attention')}`, `moe_router={slopes.get('moe_router')}`)",
            f"- **Overall Winner:** `{winner.get('motif')}` x `{winner.get('init_regime')}` (held-out val loss=`{winner.get('final_val_loss')}`, exact-match acc=`{winner.get('val_exact_match_accuracy')}`, verdict=**{winner.get('verdict')}**)",
            "",
            "### Head-to-Head Ablation Table (Matched Parameter Budget)",
            "",
            "| Motif | Init Regime | Params | Init Val Loss | Final Val Loss | Delta vs Base | Val Exact-Match | Max Grad Norm | Time (ms) | tok/s | Verdict |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for r in microlab_ablation.get("runs", []):
        lines.append(
            f"| `{r['motif']}` | `{r['init_regime']}` | {r['param_count']} | `{r['initial_val_loss']}` | "
            f"`{r['final_val_loss']}` | `{r['delta_val_loss_vs_baseline']:+.6f}` | "
            f"`{r['val_exact_match_accuracy']:.4f}` | `{r['max_grad_norm']}` | "
            f"`{r['wall_clock_ms']}` | `{r['effective_tok_per_sec']}` | **{r['verdict']}** |"
        )

    lines.extend(
        [
            "",
            "### Per-Motif CERE-OPT Init-Law Delta (`cere_opt_mined_depth_law` vs `baseline_xavier`)",
            "",
            "| Motif | Xavier Val Loss | CERE-OPT Val Loss | Delta Val Loss | Xavier Acc | CERE-OPT Acc | Init-Law Verdict |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for cmp_row in microlab_ablation.get("init_law_comparisons", []):
        lines.append(
            f"| `{cmp_row['motif']}` | `{cmp_row['baseline_xavier_val_loss']}` | "
            f"`{cmp_row['cere_opt_val_loss']}` | `{cmp_row['delta_val_loss']:+.6f}` | "
            f"`{cmp_row['baseline_xavier_acc']:.4f}` | `{cmp_row['cere_opt_acc']:.4f}` | "
            f"**{cmp_row['init_law_verdict']}** |"
        )

    report = "\n".join(lines) + "\n"
    # Defensive invariant: strictly Eastern Time, zero UTC strings
    if "UTC" in report:
        report = report.replace("UTC", "ET")
    return report


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & CLI
# ---------------------------------------------------------------------------


def run_composition_and_microlab_pipeline(
    out_dir: Path,
    nas_dir: Path | None = DEFAULT_NAS_DIR,
    adapter_dirs: Sequence[Path] | None = None,
    refusal_subspace_path: Path | None = DEFAULT_REFUSAL_SUBSPACE_PATH,
    steps: int = 80,
    d_model: int = 48,
    n_layers: int = 4,
    max_rank: int = 16,
    seed: int = 42,
    probe_live_dev: bool = False,
    dev_editswap_url: str = DEFAULT_DEV_EDITSWAP_URL,
) -> dict[str, Any]:
    """Run Upgrades #5 and #6 end-to-end and emit all JSON, Markdown, and SHA-256 manifest files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    search_dirs = list(adapter_dirs) if adapter_dirs else list(DEFAULT_ADAPTER_SEARCH_ROOTS)

    pruner = EditSwapCompositionPruner(
        refusal_subspace_path=refusal_subspace_path,
        max_rank=max_rank,
    )
    composition_audit = pruner.run_audit(
        adapter_dirs=search_dirs,
        out_dir=out_dir,
        probe_live_dev=probe_live_dev,
        dev_editswap_url=dev_editswap_url,
    )

    microlab = CereMicroLabRunner(
        nas_dir=nas_dir,
        d_model=d_model,
        n_layers=n_layers,
        steps=steps,
        seed=seed,
    )
    microlab_ablation = microlab.run_ablation()

    comp_path = out_dir / "editswap_composition_loo_audit.json"
    micro_path = out_dir / "microlab_arch_init_ablation.json"
    report_path = out_dir / "COMPOSITION_AND_MICROLAB_REPORT.md"
    manifest_path = out_dir / "composition_microlab_manifest.json"

    atomic_write_json(comp_path, composition_audit)
    atomic_write_json(micro_path, microlab_ablation)
    report_md = render_composition_and_microlab_report(composition_audit, microlab_ablation)
    atomic_write_text(report_path, report_md)

    artifact_files = [comp_path, micro_path, report_path]
    cons_art = composition_audit.get("svd_consolidation", {}).get("artifact_path")
    if cons_art and Path(cons_art).exists():
        artifact_files.append(Path(cons_art))

    manifest = {
        "schema": SCHEMA_COMPOSITION_MICROLAB_MANIFEST,
        "generated_at_et": et_now_iso(),
        "generated_at_human_et": et_now_human(),
        "out_dir": str(out_dir),
        "artifacts": {
            p.name: {
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in artifact_files
        },
    }
    atomic_write_json(manifest_path, manifest)

    return {
        "composition_audit": composition_audit,
        "microlab_ablation": microlab_ablation,
        "manifest": manifest,
        "paths": {
            "composition_audit": str(comp_path),
            "microlab_ablation": str(micro_path),
            "report_md": str(report_path),
            "manifest": str(manifest_path),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CERE RSI Upgrades #5 (EditSwap Composition & LOO Pruning) & #6 (Empirical Micro-Lab)."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON/MD/manifest artifacts.")
    parser.add_argument("--nas-dir", type=Path, default=DEFAULT_NAS_DIR, help="NAS research directory (read-only).")
    parser.add_argument(
        "--adapter-dirs",
        type=Path,
        nargs="*",
        default=None,
        help="Candidate adapter/steering directories or .safetensors files.",
    )
    parser.add_argument(
        "--refusal-subspace",
        type=Path,
        default=DEFAULT_REFUSAL_SUBSPACE_PATH,
        help="Path to refusal subspace .npy matrix (e.g., inkling_refusal_subspace_2x2304.npy).",
    )
    parser.add_argument("--steps", type=int, default=80, help="Micro-Lab AdamW training steps per run.")
    parser.add_argument("--d-model", type=int, default=48, help="Micro-Lab hidden dimension.")
    parser.add_argument("--n-layers", type=int, default=4, help="Micro-Lab layer/loop depth.")
    parser.add_argument("--max-rank", type=int, default=16, help="SVD consolidation rank cap.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--probe-live-dev",
        action="store_true",
        help="Optionally probe dev GPU 0 EditSwap (:18309); prod :18307 is strictly hard-blocked.",
    )
    parser.add_argument(
        "--dev-editswap-url",
        type=str,
        default=DEFAULT_DEV_EDITSWAP_URL,
        help="Dev EditSwap URL (default http://127.0.0.1:18309; :18307 is blocked).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_composition_and_microlab_pipeline(
        out_dir=args.out_dir,
        nas_dir=args.nas_dir,
        adapter_dirs=args.adapter_dirs,
        refusal_subspace_path=args.refusal_subspace,
        steps=args.steps,
        d_model=args.d_model,
        n_layers=args.n_layers,
        max_rank=args.max_rank,
        seed=args.seed,
        probe_live_dev=args.probe_live_dev,
        dev_editswap_url=args.dev_editswap_url,
    )
    if args.json:
        summary = {
            "generated_at_et": result["manifest"]["generated_at_et"],
            "paths": result["paths"],
            "composition_counts": result["composition_audit"]["loo_and_shapley"]["counts"],
            "svd_consolidation": result["composition_audit"]["svd_consolidation"],
            "microlab_winner": result["microlab_ablation"]["winner"],
            "promoted_candidates": result["microlab_ablation"]["promoted_candidates"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        w = result["microlab_ablation"]["winner"]
        c = result["composition_audit"]["loo_and_shapley"]["counts"]
        print(
            f"[ET {et_now_human()}] EditSwap LOO decisions={c} | "
            f"Micro-Lab winner={w['motif']} x {w['init_regime']} "
            f"(val_loss={w['final_val_loss']}, acc={w['val_exact_match_accuracy']}, verdict={w['verdict']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
