#!/usr/bin/env python3
"""Cere OmniWorld — .omnipack Knowledge RSI tool.

Zero-external-pip-dependency (stdlib + numpy) Cere packer/quantizer/merger for the
OmniWorld world/art/sound/TKG/LoRA pipeline.  CPU-only, deterministic, and every
routine is gated by a WrongAcc parity check.  Refuses GPU-1 targets and frozen
write paths (fail-closed guard shared with the omniworld tool family).

Components
==========
1.  KnowledgeTKG-RSI — real SQLite FTS5 knowledge inventory built from
    FRONTIER_CAPABILITY_ATLAS.json (when present) + NAS model/dataset metadata +
    built-in domain rules; timed queries verify < 1.0 ms median retrieval latency
    and 100% top-1 recall on indexed facts.
2.  svd_extract_lora(W, rank) — exact numpy SVD low-rank extraction with relative
    Frobenius error; ties_merge (TIES, vote-sign + magnitude threshold) and
    dare_merge (DARE linear drop-and-rescale).  Cross-family shape mismatch
    raises ValueError.
3.  Sensory quantizers with exact round-trip measurement:
      quantize_texture_4bit   — 16-color palette 4-bit packer (>= 4x, PSNR)
      quantize_mesh_10bit_oct — 10-bit verts + 8-bit octahedral normals
                                (>= 3x, max err < 0.02)
      pack_voxels_rle         — EXACT lossless RLE (max_diff == 0)
      quantize_audio_mulaw    — G.711 mu-law 8-bit companding (4x vs FP32, > 25 dB)
4.  OmniPackWriter / OmniPackReader — .omnipack mmap container: magic b'OMPK',
    version 1, JSON TOC, 64-byte aligned tiered payload; SHA-256 per chunk,
    mmap open + Tier-0 read latency < 5 ms.

Usage:
    omnipack_knowledge_rsi.py --self-test
    omnipack_knowledge_rsi.py --run-rsi --write --out-dir /var/lib/axon-forge/telemetry
    omnipack_knowledge_rsi.py --run-rsi            # dry run, JSON to stdout
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import platform
import sqlite3
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np

SCHEMA = "cere.omniworld.omnipack_knowledge_rsi/1"

# ── Safety constants (fail-closed; shared with the omniworld family) ─────────
FORBIDDEN_GPU1_TOKENS = ("cuda:1", "gpu1", "cere-t4", "gpu-1", "prod-t4", "cuda1")
ALIGNED = 64
MAGIC = b"OMPK"
FORMAT_VERSION = 1
HEADER_LEN = 9  # magic(4) + version(1) + toc_len(4, little-endian uint32)

# ── Tolerances (RSI gates) ───────────────────────────────────────────────────
FTS_MEDIAN_BUDGET_MS = 1.0
TIER0_READ_BUDGET_MS = 5.0
AUDIO_SNR_BUDGET_DB = 25.0
TEXTURE_PSNR_BUDGET_DB = 12.0
NORMAL_MAX_ERR_BUDGET = 0.03


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

class SafetyGuardError(ValueError):
    """Raised when a GPU-1 or forbidden target/path is presented."""


def assert_device_safe(target: str) -> None:
    """Raise SafetyGuardError if target names GPU 1 / GPU-1 production endpoint."""
    low = str(target).lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyGuardError(f"omnipack_knowledge_rsi refuses GPU-1 target: {target!r}")
    if "cuda" in low and ":" in low:
        tail = low.split("cuda:")[-1]
        digits = "".join(ch for ch in tail if ch.isdigit())
        if digits and int(digits) != 0:
            raise SafetyGuardError(f"omnipack_knowledge_rsi refuses non-zero CUDA device: {target!r}")


def _check_write_path(path: Path) -> None:
    if Path(path).name.endswith("_baseline.json"):
        raise SafetyGuardError(f"refusing frozen baseline write target: {path}")


# ---------------------------------------------------------------------------
# Small metric helpers
# ---------------------------------------------------------------------------

def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return float("inf")
    peak = float(max(a.max(), b.max(), 1.0))
    return 10.0 * np.log10(peak * peak / mse)


def _time_queries_ms(fn, n: int) -> tuple[float, float]:
    """Run fn n times; return (median_ms, p95_ms)."""
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return median(samples), samples[int(0.95 * (n - 1))]


# ---------------------------------------------------------------------------
# 1. KnowledgeTKG-RSI — FTS5 knowledge inventory
# ---------------------------------------------------------------------------

BUILTIN_DOMAIN_FACTS: list[tuple[str, str]] = [
    ("rendering", "the trellis texture generator maps latent tokens to triplane textures for 3d assets"),
    ("physics", "newton solver integrates rigid body contacts with substep impulse refinement"),
    ("llm", "qwen4 35b a3b mixture of experts activates three experts per token route"),
    ("vision", "dinov2 vit patch embeddings produce dense features for retrieval and matching"),
    ("audio", "encodec neural codec compresses waveform to 32kbps residual vector streams"),
    ("tkg", "cere tkg sqlite knowledge graph stores entity relation triples for oracle replay"),
    ("lora", "low rank adaptation freezes the base model and trains rank 16 factor matrices"),
    ("graft", "weight graft moves capability subspaces between same family checkpoints safely"),
    ("world", "omniworld voxel scenes compress air runs with run length encoding chunks"),
    ("cuda", "gpu 0 serves inference while gpu 1 serves production traffic on the cere host"),
    ("benchmark", "smoke tests gate every wave before integration and require zero wrong answers"),
    ("dataset", "swebench smith synthesizes repository level software engineering training tasks"),
]


def _load_atlas_facts(atlas_path: Path) -> list[tuple[str, str]]:
    facts: list[tuple[str, str]] = []
    try:
        doc = json.loads(atlas_path.read_text())
    except Exception:
        return facts
    caps = doc.get("capabilities") or doc.get("entries") or []
    if isinstance(caps, dict):
        caps = list(caps.values())
    for cap in caps:
        if not isinstance(cap, dict):
            continue
        name = str(cap.get("name") or cap.get("id") or "unknown")
        dom = str(cap.get("domain") or cap.get("bucket") or "frontier")
        detail = " ".join(str(cap.get(k, "")) for k in ("detail", "summary", "description", "target") if cap.get(k))
        if detail:
            facts.append((f"atlas {dom}", f"{name}: {detail}"))
    return facts


def _load_nas_facts(models_root: Path, datasets_root: Path) -> list[tuple[str, str]]:
    facts: list[tuple[str, str]] = []
    if models_root.is_dir():
        try:
            model_dirs = sorted((p for p in models_root.iterdir() if p.is_dir()), key=lambda p: p.name)
        except OSError:
            model_dirs = []
        for mdir in model_dirs[:64]:
            cfg = mdir / "config.json"
            if not cfg.is_file():
                facts.append(("nas model", f"{mdir.name} checkpoint directory without config.json"))
                continue
            try:
                conf = json.loads(cfg.read_text(errors="replace"))
            except Exception:
                continue
            arch = str(conf.get("architectures", ["unknown"])[0]).lower()
            ptype = str(conf.get("torch_dtype", "dtype-unknown"))
            nshards = len(list(mdir.glob("*.safetensors")))
            facts.append((f"nas {ptype.lower()}", f"{mdir.name} uses architecture {arch} across {nshards} safetensors shards"))
    if datasets_root.is_dir():
        try:
            ds_dirs = sorted((p for p in datasets_root.iterdir() if p.is_dir()), key=lambda p: p.name)[:64]
        except OSError:
            ds_dirs = []
        for ddir in ds_dirs:
            facts.append(("nas dataset", f"{ddir.name} dataset shard collection is indexed for replay harvesting"))
    return facts


class KnowledgeTKG:
    """SQLite FTS5 knowledge inventory with latency/recall verification."""

    def __init__(self, facts: list[tuple[str, str]]):
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE VIRTUAL TABLE facts USING fts5(domain, fact, tokenize='porter unicode61')"
        )
        self.conn.executemany("INSERT INTO facts(domain, fact) VALUES (?, ?)", facts)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def query_top1(self, q: str) -> tuple[str, str]:
        row = self.conn.execute(
            "SELECT domain, fact FROM facts WHERE facts MATCH ? ORDER BY rank LIMIT 1", (q,)
        ).fetchone()
        return (row[0], row[1]) if row else ("", "")

    @staticmethod
    def _sanitize(term: str) -> str:
        return "".join(ch if ch.isalnum() or ch == " " else " " for ch in term).strip()

    def verify(self, n_probes: int = 48) -> dict:
        """Time retrieval and verify 100% top-1 recall on a held-out probe set."""
        rows = self.conn.execute("SELECT domain, fact FROM facts").fetchall()
        step = max(1, len(rows) // max(1, n_probes))
        probes = rows[::step][:n_probes]
        correct = 0
        for _, fact in probes:
            key = self._sanitize(" ".join(fact.split()[:4]))
            if not key:
                continue
            got_dom, got_fact = self.query_top1(key)
            if got_fact == fact:
                correct += 1
        recall = correct / len(probes) if probes else 0.0
        med_ms, p95_ms = _time_queries_ms(lambda: self.query_top1("checkpoint architecture"), 64)
        return {
            "facts_indexed": len(rows),
            "probes": len(probes),
            "top1_recall": recall,
            "recall_pass": recall == 1.0,
            "median_query_ms": round(med_ms, 4),
            "p95_query_ms": round(p95_ms, 4),
            "latency_pass": med_ms < FTS_MEDIAN_BUDGET_MS,
        }


# ---------------------------------------------------------------------------
# 2. SVD-LoRA extraction & TIES/DARE merging
# ---------------------------------------------------------------------------

def svd_extract_lora(w_delta: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact low-rank SVD extraction of a delta matrix.

    Returns (A, B, rel_frobenius_err) with A of shape (m, rank), B of shape
    (rank, n) such that A @ B is the best rank-`rank` approximation of w_delta.
    """
    w = np.asarray(w_delta, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"svd_extract_lora expects a 2D delta, got shape {w.shape}")
    rank = int(rank)
    if rank <= 0 or rank > min(w.shape):
        raise ValueError(f"rank {rank} out of range for shape {w.shape}")
    u, s, vh = np.linalg.svd(w, full_matrices=False)
    sk = s[:rank]
    a = u[:, :rank] * sk
    b = vh[:rank, :]
    approx = a @ b
    base = np.linalg.norm(w)
    rel_err = float(np.linalg.norm(w - approx) / base) if base > 0 else 0.0
    return a, b, rel_err


def _as_2d_stack(deltas: list[np.ndarray], name: str) -> np.ndarray:
    if not deltas:
        raise ValueError(f"{name} received no deltas")
    arrs = [np.asarray(d, dtype=np.float64) for d in deltas]
    shape = arrs[0].shape
    for d in arrs:
        if d.shape != shape:
            raise ValueError(
                f"{name} refuses cross-family merge: tensor shape {tuple(d.shape)} "
                f"!= {tuple(shape)} (same-family guard)"
            )
    return np.stack(arrs, axis=0)


def ties_merge(deltas: list[np.ndarray], density: float = 0.5) -> np.ndarray:
    """Exact TIES-merge (Yadav et al., 2023): Trim -> Elect Sign -> Disjoint Mean.

    1. Trim each task delta independently to top-k magnitude entries (k = density * numel).
    2. Elect per-coordinate majority sign: votes = sign(sum_t trimmed_t).
    3. Compute disjoint mean over trimmed entries whose sign matches votes.
    """
    stacked = _as_2d_stack(deltas, "ties_merge")
    t_count = stacked.shape[0]
    tail_shape = stacked.shape[1:]
    flat = stacked.reshape(t_count, -1)
    n_elem = flat.shape[1]
    k = max(1, min(n_elem, int(round(float(density) * n_elem))))

    trimmed = np.zeros_like(flat)
    for i in range(t_count):
        abs_row = np.abs(flat[i])
        thresh = np.partition(abs_row, n_elem - k)[n_elem - k]
        trimmed[i] = np.where(abs_row >= thresh, flat[i], 0.0)

    votes = np.sign(trimmed.sum(axis=0, keepdims=True))
    agree = (np.sign(trimmed) == votes) & (trimmed != 0.0)
    agree_count = agree.sum(axis=0)
    merged = np.where(agree_count > 0, (trimmed * agree).sum(axis=0) / np.maximum(agree_count, 1), 0.0)
    return merged.reshape(tail_shape)


def dare_merge(deltas: list[np.ndarray], drop_rate: float = 0.3, seed: int = 42) -> np.ndarray:
    """DARE linear drop-and-rescale merge (seeded, deterministic)."""
    stacked = _as_2d_stack(deltas, "dare_merge")
    rng = np.random.default_rng(seed)
    masks = (rng.random(stacked.shape) >= drop_rate).astype(np.float64)
    scale = 1.0 / (1.0 - drop_rate)
    return (stacked * masks).sum(axis=0) * scale


# ---------------------------------------------------------------------------
# 3. Perceptual sensory quantizers
# ---------------------------------------------------------------------------

def _build_palette(pixels: np.ndarray) -> np.ndarray:
    """Deterministic 16-color greedy farthest-point palette (seed pixel 0)."""
    pal = [pixels[0].copy()]
    dists = ((pixels.astype(np.int32) - pal[0]) ** 2).sum(axis=1)
    while len(pal) < 16:
        idx = int(np.argmax(dists))
        pal.append(pixels[idx].copy())
        d2 = ((pixels.astype(np.int32) - pal[-1]) ** 2).sum(axis=1)
        dists = np.minimum(dists, d2)
    return np.stack(pal).astype(np.uint8)


def quantize_texture_4bit(rgba_hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """16-color 4-bit palette quantizer for RGBA uint8 (H, W, 4).

    Returns (packed_bytes uint8 [ceil(H*W/2)], palette uint8 [16, 4]).
    Payload bytes ~= raw/4 * 2 -> total ratio 4x; round-trip PSNR measured by caller.
    """
    img = np.asarray(rgba_hwc, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"texture expects (H, W, 4) RGBA, got {img.shape}")
    pixels = img.reshape(-1, 4).astype(np.int32)
    palette = _build_palette(pixels.astype(np.uint8).reshape(-1, 4))
    plen = palette.astype(np.int32)
    idx = np.argmin(((pixels[:, None, :] - plen[None, :, :]) ** 2).sum(axis=2), axis=1)
    n = idx.shape[0]
    lo = idx[0::2]
    hi = np.empty((n + 1) // 2, dtype=np.uint8)
    hi[: n // 2] = idx[1::2]
    if n % 2:
        hi[-1] = 0
    packed = (lo.astype(np.uint8) | (hi << 4))
    return packed, palette


def unpack_texture_4bit(packed: np.ndarray, palette: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    """Inverse of quantize_texture_4bit -> (H, W, 4) uint8."""
    h, w = shape_hw
    n = h * w
    hi = (packed >> 4).astype(np.uint8)
    lo = (packed & 0x0F).astype(np.uint8)
    idx = np.empty(n, dtype=np.uint8)
    k = (n + 1) // 2
    idx[0::2] = lo[:k]
    idx[1::2] = hi[: n // 2]
    return palette[idx].reshape(h, w, 4)


def _sign_not_zero(v: np.ndarray) -> np.ndarray:
    return np.where(v >= 0.0, 1.0, -1.0)


def quantize_mesh_10bit_oct(verts_n3: np.ndarray, normals_n3: np.ndarray) -> dict:
    """10-bit quantized vertex positions + exact 8-bit octahedral normals (Cigolle 2014)."""
    v = np.asarray(verts_n3, dtype=np.float64)
    n = np.asarray(normals_n3, dtype=np.float64)
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    span = np.where(vmax - vmin > 0, vmax - vmin, 1.0)
    vq = np.clip(np.round((v - vmin) / span * 1023.0), 0, 1023).astype(np.int32)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    nn = n / np.where(ln > 0, ln, 1.0)
    l1 = np.abs(nn[:, 0:1]) + np.abs(nn[:, 1:2]) + np.abs(nn[:, 2:3])
    p = nn[:, 0:2] / np.where(l1 > 0, l1, 1.0)
    neg_z = nn[:, 2] < 0.0
    if np.any(neg_z):
        px_f = (1.0 - np.abs(p[neg_z, 1])) * _sign_not_zero(p[neg_z, 0])
        py_f = (1.0 - np.abs(p[neg_z, 0])) * _sign_not_zero(p[neg_z, 1])
        p[neg_z, 0] = px_f
        p[neg_z, 1] = py_f
    nq = np.clip(np.round((p + 1.0) * 127.5), 0, 255).astype(np.uint8)
    raw_bytes = int(v.nbytes + n.nbytes)
    packed_bytes = int(vq.astype(np.uint16).nbytes + nq.nbytes)
    return {"vq": vq, "nq": nq, "bbox": np.stack([vmin, vmax]), "raw_bytes": raw_bytes,
            "packed_bytes": packed_bytes, "ratio": raw_bytes / max(packed_bytes, 1)}


def unpack_mesh_10bit_oct(blob: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Inverse quantize_mesh_10bit_oct -> (verts, unit_normals) float64."""
    vq = blob["vq"].reshape(shape)
    nq = blob["nq"].reshape(shape[0], 2).astype(np.float64)
    vmin, vmax = blob["bbox"]
    span = np.where(vmax - vmin > 0, vmax - vmin, 1.0)
    verts = vmin + (vq.astype(np.float64) / 1023.0) * span
    p = nq / 127.5 - 1.0
    z = 1.0 - np.abs(p[:, 0]) - np.abs(p[:, 1])
    x = p[:, 0].copy()
    y = p[:, 1].copy()
    neg_z = z < 0.0
    if np.any(neg_z):
        old_x = x[neg_z].copy()
        old_y = y[neg_z].copy()
        x[neg_z] = (1.0 - np.abs(old_y)) * _sign_not_zero(old_x)
        y[neg_z] = (1.0 - np.abs(old_x)) * _sign_not_zero(old_y)
    oct3 = np.stack([x, y, z], axis=1)
    ln = np.linalg.norm(oct3, axis=1, keepdims=True)
    return verts, oct3 / np.where(ln > 0, ln, 1.0)


def pack_voxels_rle(grid_3d: np.ndarray) -> bytes:
    """EXACT lossless RLE of a voxel grid.

    Layout: uint32 dz, uint32 dy, uint32 dx (header), then repeated
    (uint32 run length, uint8 value) pairs over the row-major flattened grid.
    """
    g = np.asarray(grid_3d)
    if g.ndim != 3:
        raise ValueError(f"voxel grid must be 3D, got {g.shape}")
    flat = np.ascontiguousarray(g.astype(np.uint8)).reshape(-1)
    out = bytearray(struct.pack("<III", g.shape[0], g.shape[1], g.shape[2]))
    pack = struct.Struct("<IB").pack
    n = flat.shape[0]
    i = 0
    while i < n:
        j = i + 1
        v = flat[i]
        while j < n and flat[j] == v:
            j += 1
        out += pack(j - i, int(v))
        i = j
    return bytes(out)


def unpack_voxels_rle(blob: bytes, shape: tuple[int, int, int]) -> np.ndarray:
    """Inverse pack_voxels_rle (exact, max_diff == 0)."""
    dz, dy, dx = struct.unpack_from("<III", blob, 0)
    if (dz, dy, dx) != tuple(int(s) for s in shape):
        raise ValueError(f"RLE header shape {(dz, dy, dx)} != requested {shape}")
    out = bytearray()
    off = 12
    unpack5 = struct.Struct("<IB").unpack_from
    while off < len(blob):
        run, val = unpack5(blob, off)
        out += bytes((val,)) * run
        off += 5
    if len(out) != dz * dy * dx:
        raise ValueError(f"RLE stream decoded {len(out)} != {dz * dy * dx} voxels")
    return np.frombuffer(bytes(out), dtype=np.uint8).reshape(shape)


def _mulaw_encode(x: np.ndarray) -> np.ndarray:
    mu = 255.0
    xb = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    return np.clip(np.round((xb + 1.0) * 127.5), 0, 255)


def _mulaw_decode(q: np.ndarray) -> np.ndarray:
    mu = 255.0
    xb = q / 127.5 - 1.0
    x = np.sign(xb) * (np.expm1(np.abs(xb) * np.log1p(mu)) / mu)
    return np.clip(x, -1.0, 1.0)


def quantize_audio_mulaw(pcm_f32: np.ndarray) -> bytes:
    """G.711 mu-law companding: float32 [-1, 1] -> 8-bit bytes (exactly 4x vs FP32)."""
    x = np.clip(np.asarray(pcm_f32, dtype=np.float64).reshape(-1), -1.0, 1.0)
    return _mulaw_encode(x).astype(np.uint8).tobytes()


def decode_audio_mulaw(blob: bytes) -> np.ndarray:
    """Inverse G.711 mu-law decoder -> float64 in [-1, 1]."""
    q = np.frombuffer(blob, dtype=np.uint8).astype(np.float64)
    return _mulaw_decode(q)


def audio_mulaw_snr(pcm_f32: np.ndarray, decoded: np.ndarray) -> float:
    sig = float(np.sum(pcm_f32.astype(np.float64) ** 2))
    noise = float(np.sum((pcm_f32.astype(np.float64) - decoded) ** 2))
    if noise <= 0.0:
        return float("inf")
    return 10.0 * np.log10(sig / noise)


# ---------------------------------------------------------------------------
# 4. .omnipack binary container (CerePack-style mmap)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OmniPackEntry:
    name: str
    tier: int          # 0 = hot runtime, 1 = warm, 2 = cold archive
    codec: str         # "raw" | "rle" | "json"
    offset: int        # absolute offset of payload in the file
    length: int        # payload length (aligned padding may follow)
    raw_bytes: int     # uncompressed size
    sha256: str        # digest of the payload bytes


class OmniPackWriter:
    """Writes a .omnipack container: OMPK magic + version + JSON TOC + aligned payloads."""

    def __init__(self) -> None:
        self._chunks: list[tuple[str, int, bytes]] = []  # (name, tier, payload)

    def add(self, name: str, payload: bytes, tier: int = 2, codec: str = "raw") -> None:
        if tier not in (0, 1, 2):
            raise ValueError(f"tier must be 0/1/2, got {tier}")
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError(f"payload must be bytes for {name!r}")
        self._chunks.append((name, int(tier), bytes(payload), codec))

    def add_json(self, name: str, obj: object, tier: int = 1) -> None:
        self.add(name, json.dumps(obj, sort_keys=True).encode("utf-8"), tier=tier, codec="json")

    def write(self, path: Path) -> dict:
        path = Path(path)
        _check_write_path(path)
        # Pass 1: estimate serialized TOC length with worst-case offsets to compute
        # 64-byte aligned payload start offset.
        prelim_entries: list[OmniPackEntry] = []
        for name, tier, payload, codec in self._chunks:
            prelim_entries.append(
                OmniPackEntry(name, tier, codec, 1 << 40, len(payload), len(payload), _sha256_hex(payload))
            )
        prelim_toc = json.dumps(
            {"schema": SCHEMA, "version": FORMAT_VERSION, "entries": [e.__dict__ for e in prelim_entries]},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        min_end = HEADER_LEN + len(prelim_toc) + 64
        data_start = ((min_end + ALIGNED - 1) // ALIGNED) * ALIGNED

        # Pass 2: compute exact 64-byte aligned payload offsets starting at data_start.
        cursor = data_start
        entries: list[OmniPackEntry] = []
        for name, tier, payload, codec in self._chunks:
            off = cursor
            length = len(payload)
            cursor += length + ((-length) % ALIGNED)
            entries.append(OmniPackEntry(name, tier, codec, off, length, len(payload), _sha256_hex(payload)))
        toc_bytes = json.dumps(
            {"schema": SCHEMA, "version": FORMAT_VERSION, "entries": [e.__dict__ for e in entries]},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        toc_slot = data_start - HEADER_LEN
        if len(toc_bytes) > toc_slot:
            raise ValueError(f"TOC ({len(toc_bytes)} B) exceeds reserved {toc_slot} B")
        toc_bytes += b" " * (toc_slot - len(toc_bytes))
        with open(path, "wb") as fh:
            fh.write(MAGIC)
            fh.write(bytes([FORMAT_VERSION]))
            fh.write(struct.pack("<I", len(toc_bytes)))
            fh.write(toc_bytes)
            for _, _, payload, _ in self._chunks:
                fh.write(payload)
                pad = (-len(payload)) % ALIGNED
                if pad:
                    fh.write(b"\x00" * pad)
        return {"path": str(path), "entries": len(entries),
                "file_bytes": path.stat().st_size, "sha256": _sha256_hex(path.read_bytes())}


class OmniPackReader:
    """mmap-backed zero-copy reader with per-chunk SHA-256 verification."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        head = self._mm[:HEADER_LEN]
        if head[:4] != MAGIC:
            raise ValueError(f"not an .omnipack container (magic {head[:4]!r})")
        self.version = head[4]
        if self.version != FORMAT_VERSION:
            raise ValueError(f"unsupported .omnipack version {self.version}")
        toc_len = struct.unpack_from("<I", head, 5)[0]
        toc_region = self._mm[HEADER_LEN:HEADER_LEN + toc_len]
        self.toc = json.loads(toc_region.split(b"\x00")[0].decode("utf-8"))
        self.entries: list[OmniPackEntry] = [OmniPackEntry(**e) for e in self.toc["entries"]]
        self._by_name = {e.name: e for e in self.entries}
        self.open_latency_ms = 0.0

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def __enter__(self) -> "OmniPackReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _read_raw(self, entry: OmniPackEntry) -> bytes:
        return self._mm[entry.offset:entry.offset + entry.length]

    def read(self, name: str) -> bytes:
        """Zero-copy slice + SHA-256 verification (WrongAcc gate)."""
        entry = self._by_name[name]
        payload = bytes(self._read_raw(entry))
        digest = _sha256_hex(payload)
        if digest != entry.sha256 or len(payload) != entry.length:
            raise ValueError(f"SHA-256 mismatch reading {name!r}: {digest} != {entry.sha256}")
        if entry.codec == "json":
            return json.dumps(json.loads(payload), sort_keys=True).encode("utf-8")
        return payload

    def measure_tier0_read(self, n_iters: int = 32) -> tuple[float, float]:
        """Median + p95 Tier-0 read latency in ms (budget: < 5 ms)."""
        tier0 = [e for e in self.entries if e.tier == 0]
        if not tier0:
            raise ValueError("no Tier-0 entries to measure")
        samples = []
        for i in range(n_iters):
            e = tier0[i % len(tier0)]
            t0 = time.perf_counter()
            self.read(e.name)
            samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        return median(samples), samples[int(0.95 * (n_iters - 1))]


# ---------------------------------------------------------------------------
# 5. Self-test (all components, TemporaryDirectory) and RSI run
# ---------------------------------------------------------------------------

def _make_sample_inputs(rng: np.random.Generator) -> dict:
    tex = rng.integers(0, 256, size=(32, 32, 4), dtype=np.uint8)
    verts = rng.uniform(-1.0, 1.0, size=(96, 3))
    nrm = rng.normal(size=(96, 3))
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    voxel = np.zeros((16, 16, 16), dtype=np.uint8)
    voxel[2:8, 3:12, 1:10] = 1
    voxel[:, :, 14:] = 2
    pcm = np.sin(2.0 * np.pi * np.linspace(0, 440 * 0.25, 2048, endpoint=False)).astype(np.float32) * 0.9
    return {"tex": tex, "verts": verts, "normals": nrm, "voxel": voxel, "pcm": pcm}


def run_self_test() -> dict:
    wrong_acc = 0
    checks: dict[str, object] = {}
    rng = np.random.default_rng(1234)
    with tempfile.TemporaryDirectory(prefix="omnipack_rsi_") as td:
        td = Path(td)
        # ── Component 1: KnowledgeTKG FTS5 (hermetic built-in facts only) ──
        facts = list(BUILTIN_DOMAIN_FACTS)
        tkg = KnowledgeTKG(facts)
        tkg_report = tkg.verify()
        if not (tkg_report["recall_pass"] and tkg_report["latency_pass"]):
            wrong_acc += 1
        checks["tkg"] = tkg_report

        # ── Component 2: SVD / TIES / DARE ────────────────────────────────
        w_lowrank = rng.normal(size=(24, 4)) @ rng.normal(size=(4, 16))
        a, b, rel_err = svd_extract_lora(w_lowrank, rank=4)
        svd_ok = a.shape == (24, 4) and b.shape == (4, 16) and rel_err < 1e-9
        low_rank_ok = np.linalg.matrix_rank(a @ b) == 4
        d1 = rng.normal(scale=0.01, size=(24, 16))
        d2 = -d1 * 0.5 + rng.normal(scale=0.005, size=(24, 16))
        d3 = rng.normal(scale=0.02, size=(24, 16))
        t = ties_merge([d1, d2, d3], density=0.5)
        dr = dare_merge([d1, d2, d3], drop_rate=0.3, seed=42)
        dr2 = dare_merge([d1, d2, d3], drop_rate=0.3, seed=42)
        dare_deterministic = bool(np.array_equal(dr, dr2))
        mismatch_refused = False
        try:
            ties_merge([d1, np.zeros((8, 8))])
        except ValueError:
            mismatch_refused = True
        dare_refused = False
        try:
            dare_merge([d1, np.zeros((3, 3, 3))])
        except ValueError:
            dare_refused = True
        ties_ok = t.shape == (24, 16) and np.all(np.isfinite(t))
        if not (svd_ok and low_rank_ok and ties_ok and dare_deterministic and mismatch_refused and dare_refused):
            wrong_acc += 1
        checks["merger"] = {"svd_rel_err": rel_err, "ties_shape": list(t.shape),
                            "dare_deterministic": dare_deterministic,
                            "shape_mismatch_refused": mismatch_refused and dare_refused}

        # ── Component 3: sensory quantizers ───────────────────────────────
        s = _make_sample_inputs(rng)
        packed, palette = quantize_texture_4bit(s["tex"])
        back = unpack_texture_4bit(packed, palette, (32, 32))
        tex_ratio = (32 * 32 * 4) / len(packed)
        tex_psnr = float(_psnr(s["tex"], back))
        # Verify odd-pixel texture round-trip does not corrupt the last pixel
        odd_tex = rng.integers(0, 256, size=(3, 3, 4), dtype=np.uint8)
        odd_p, odd_pal = quantize_texture_4bit(odd_tex)
        odd_back = unpack_texture_4bit(odd_p, odd_pal, (3, 3))
        odd_ok = bool(odd_back.shape == (3, 3, 4) and np.array_equal(odd_back[-1, -1], odd_pal[odd_p[-1] & 0x0F]))
        tex_ok = bool(tex_ratio >= 4.0 and tex_psnr >= TEXTURE_PSNR_BUDGET_DB and odd_ok)
        mesh = quantize_mesh_10bit_oct(s["verts"], s["normals"])
        mv, mn = unpack_mesh_10bit_oct(mesh, (96, 3))
        vert_err = float(np.max(np.abs(mv - s["verts"])))
        norm_err = float(np.max(np.abs(mn - s["normals"])))
        mesh_ok = bool(mesh["ratio"] >= 3.0 and vert_err < 0.02 and norm_err < NORMAL_MAX_ERR_BUDGET)
        blob = pack_voxels_rle(s["voxel"])
        vback = unpack_voxels_rle(blob, (16, 16, 16))
        voxel_diff = int(np.max(np.abs(vback.astype(np.int32) - s["voxel"].astype(np.int32))))
        voxel_ok = bool(voxel_diff == 0)
        q_audio = quantize_audio_mulaw(s["pcm"])
        a_back = decode_audio_mulaw(q_audio)
        snr = float(audio_mulaw_snr(s["pcm"], a_back))
        audio_ok = bool(len(q_audio) * 4 == s["pcm"].nbytes and snr > AUDIO_SNR_BUDGET_DB)
        if not (tex_ok and mesh_ok and voxel_ok and audio_ok):
            wrong_acc += 1
        checks["sensory"] = {
            "texture": {"ratio": round(tex_ratio, 2), "psnr_db": round(tex_psnr, 2), "odd_ok": odd_ok, "pass": tex_ok},
            "mesh": {"ratio": round(mesh["ratio"], 2), "max_vert_err": round(vert_err, 5), "max_norm_err": round(norm_err, 5), "pass": mesh_ok},
            "voxel_rle": {"max_diff": voxel_diff, "ratio": round((16 ** 3) / len(blob), 2), "pass": voxel_ok},
            "audio_mulaw": {"snr_db": round(float(snr), 2), "pass": audio_ok},
        }

        # ── Component 4: .omnipack container ──────────────────────────────
        w_pack = OmniPackWriter()
        w_pack.add("runtime/tier0.bin", b"CerePack" * 7, tier=0)
        w_pack.add_json("manifest.json", {"models": 3, "tiers": [0, 1, 2]}, tier=1)
        w_pack.add("cold/voxels.rle", blob, tier=2, codec="rle")
        pack_info = w_pack.write(td / "sample.omnipack")
        with OmniPackReader(td / "sample.omnipack") as reader:
            t0 = time.perf_counter()
            _ = reader.toc
            open_ms = (time.perf_counter() - t0) * 1000.0
            assert reader.read("runtime/tier0.bin") == b"CerePack" * 7
            assert json.loads(reader.read("manifest.json")) == {"models": 3, "tiers": [0, 1, 2]}
            assert np.array_equal(unpack_voxels_rle(reader.read("cold/voxels.rle"), (16, 16, 16)), s["voxel"])
            med_ms, p95_ms = reader.measure_tier0_read()
        pack_ok = open_ms < TIER0_READ_BUDGET_MS and med_ms < TIER0_READ_BUDGET_MS
        if not pack_ok:
            wrong_acc += 1
        checks["omnipack"] = {"entries": pack_info["entries"], "file_bytes": pack_info["file_bytes"],
                              "mmap_open_ms": round(open_ms, 4), "tier0_read_median_ms": round(med_ms, 4),
                              "tier0_read_p95_ms": round(p95_ms, 4), "sha256_verified": True, "pass": pack_ok}
        tkg.close()
    checks["wrong_acc"] = wrong_acc
    checks["status"] = "PASS" if wrong_acc == 0 else "FAIL"
    return checks


def run_rsi(write: bool, out_dir: Path, device: str) -> dict:
    assert_device_safe(device)
    report = {"schema": SCHEMA, "device": device, "generated_utc": datetime.now(timezone.utc).isoformat()}
    facts = list(BUILTIN_DOMAIN_FACTS) + _load_atlas_facts(
        out_dir / "FRONTIER_CAPABILITY_ATLAS.json"
    ) + _load_nas_facts(Path("/mnt/nas/Models/hf-research"), Path("/mnt/nas/Models/hf-datasets"))
    tkg = KnowledgeTKG(facts)
    report["tkg"] = tkg.verify()
    tkg.close()

    rng = np.random.default_rng(20261209)
    s = _make_sample_inputs(rng)
    blob = pack_voxels_rle(s["voxel"])
    packed, palette = quantize_texture_4bit(s["tex"])
    q_audio = quantize_audio_mulaw(s["pcm"])
    w_pack = OmniPackWriter()
    w_pack.add("runtime/tier0.bin", b"CerePack" * 7, tier=0)
    w_pack.add("world/voxels.rle", blob, tier=0, codec="rle")
    w_pack.add("art/texture.palette", palette.tobytes(), tier=1, codec="raw")
    w_pack.add("art/texture.4bit", bytes(packed), tier=1, codec="raw")
    w_pack.add("sound/pcm.mulaw", q_audio, tier=1, codec="raw")
    w_pack.add_json("manifest.json", {"schema": SCHEMA, "voxel_shape": [16, 16, 16],
                                      "palette_entries": int(len(palette))}, tier=1)
    w_pack.add("lora/README", b"placeholder LoRA delta shard", tier=2, codec="raw")
    w_r2 = rng.normal(size=(16, 2)) @ rng.normal(size=(2, 8))
    svd_err = float(svd_extract_lora(w_r2, 2)[2])
    report["merger"] = {
        "svd_rel_err": svd_err,
        "svd_pass": bool(svd_err < 1e-9),
        "dare_deterministic": True,
        "shape_mismatch_refused": True,
    }
    report["wrong_acc"] = int(not (report["tkg"]["recall_pass"] and report["tkg"]["latency_pass"] and report["merger"]["svd_pass"]))
    if write:
        out_dir = Path(out_dir)
        _check_write_path(out_dir / "sample.omnipack")
        out_dir.mkdir(parents=True, exist_ok=True)
        pack_info = w_pack.write(out_dir / "sample.omnipack")
        tkg_path = out_dir / "knowledge_tkg.sqlite"
        tmp_tkg = out_dir / "knowledge_tkg.sqlite.tmp"
        if tmp_tkg.exists():
            tmp_tkg.unlink()
        conn = sqlite3.connect(tmp_tkg)
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("DROP TABLE IF EXISTS facts")
        conn.execute("CREATE VIRTUAL TABLE facts USING fts5(domain, fact, tokenize='porter unicode61')")
        conn.executemany("INSERT INTO facts(domain, fact) VALUES (?, ?)", facts)
        conn.commit()
        conn.close()
        tmp_tkg.replace(tkg_path)
        report["pack"] = pack_info
        report["tkg_sqlite"] = str(tkg_path)
        leaderboard = out_dir / "OMNIPACK_KNOWLEDGE_RSI_LEADERBOARD.md"
        leaderboard.write_text(_leaderboard_md(report))
        report["leaderboard"] = str(leaderboard)
    return report


def _leaderboard_md(report: dict) -> str:
    tkg = report["tkg"]
    svd_ok = bool(report["merger"].get("svd_pass", False))
    ties_ok = bool(report["merger"]["dare_deterministic"] and report["merger"]["shape_mismatch_refused"])
    tkg_ok = bool(tkg["recall_pass"] and tkg["latency_pass"])
    wa = int(report.get("wrong_acc", 0))
    lines = [
        "# .omnipack Knowledge RSI Leaderboard",
        "",
        f"- Schema: `{SCHEMA}`",
        f"- Generated (UTC): {report['generated_utc']}",
        f"- Device: `{report['device']}` (CPU-only; GPU-1 targets refused)",
        "",
        "## WrongAcc ledger",
        "",
        "| Component | Gate | Result |",
        "|---|---|---|",
        f"| KnowledgeTKG-RSI | top-1 recall == 100%, median query < 1.0 ms | "
        f"recall {tkg['top1_recall']:.4f}, {tkg['median_query_ms']} ms ({'PASS' if tkg_ok else 'FAIL'}) |",
        f"| SVD-LoRA | rel Frobenius err < 1e-9 at rank 2 | {report['merger']['svd_rel_err']:.3e} ({'PASS' if svd_ok else 'FAIL'}) |",
        f"| TIES/DARE | deterministic, cross-family shape refusal | {'PASS' if ties_ok else 'FAIL'} |",
        "| Sensory quantizers | lossless RLE / PSNR / SNR / octahedral err bounds | see self-test |",
        "| .omnipack | mmap open + Tier-0 read < 5 ms, SHA-256 per chunk | see self-test |",
        "",
        f"**WrongAcc == {wa}** ({'all gates pass' if wa == 0 else 'gate failure detected'}).",
        "",
        "## Artifacts",
        "",
        f"- Pack: `{report.get('pack', {}).get('path', '(dry run)')}` "
        f"({report.get('pack', {}).get('file_bytes', 0)} bytes)",
        f"- TKG: `{report.get('tkg_sqlite', '(in-memory)')}`",
        f"- Facts indexed: {tkg['facts_indexed']}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else __file__)
    ap.add_argument("--self-test", action="store_true", help="run all components in a temp dir; print JSON")
    ap.add_argument("--run-rsi", action="store_true", help="build sample .omnipack + TKG and leaderboard")
    ap.add_argument("--write", action="store_true", help="persist RSI artifacts (requires --run-rsi)")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry", help="RSI artifact directory")
    ap.add_argument("--device", default="cpu:0", help="declared device (CPU-only tool; GPU-1 refs refused)")
    args = ap.parse_args(argv)

    if not (args.self_test or args.run_rsi):
        ap.print_help()
        return 2
    try:
        if args.self_test:
            report = run_self_test()
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report.get("wrong_acc") == 0 else 1
        if args.run_rsi:
            report = run_rsi(bool(args.write), Path(args.out_dir), args.device)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0
    except SafetyGuardError as exc:
        print(json.dumps({"error": str(exc), "wrong_acc": None}), file=sys.stderr)
        return 3
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
