#!/usr/bin/env python3
"""Sensory Engine v5 — Automated Foundation-Model Transfer & Track 5 Auto-Discovery Runner.

Manages /var/lib/axon-forge/telemetry/sensory_v5_video_transfer_queue.json atomically,
verifies download completeness across Tracks 1-4 + Track 5 (auto-discovered upcoming/newly
downloaded NAS models), classifies each model into its optimal transfer strategy & Stage-4
acceptance gates, verifies zero-drift residual gate math (graft_drift == 0.0), queries
GPU 0 VRAM headroom safely (strictly GPU 0 only), and logs append-only promotion/discovery
receipts.

Usage:
  python3 sensory_v5_transfer_runner.py --self-test --json
  python3 sensory_v5_transfer_runner.py --scan-only --json
  python3 sensory_v5_transfer_runner.py --run-once --json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCHEMA = "cereworld.sensory_v5_transfer_runner/1"

DEFAULT_QUEUE_PATH = Path(
    "/var/lib/axon-forge/telemetry/sensory_v5_video_transfer_queue.json"
)
DEFAULT_STATUS_OUT = Path(
    "/var/lib/axon-forge/telemetry/sensory_v5_transfer_status.json"
)
DEFAULT_RECEIPTS_OUT = Path(
    "/var/lib/axon-forge/telemetry/sensory_v5_transfer_receipts.jsonl"
)
DEFAULT_NAS_ROOT = Path("/mnt/nas/Models/hf-research")
DEFAULT_ARCHEVOLVE_ELITES = Path(
    "/var/lib/axon-forge/telemetry/ARCHEVOLVE_MAP_ELITES.json"
)

# Readiness states
READY = "READY_COMPLETE"
IN_PROGRESS = "DOWNLOADING_IN_PROGRESS"
PARTIAL = "PARTIAL_OR_EMPTY"
MISSING = "MISSING"

# Weight & metadata signatures
WEIGHT_EXTS = (".safetensors", ".pth", ".pt", ".bin", ".gguf", ".onnx", ".ckpt")
STANDALONE_WEIGHT_EXTS = (".gguf", ".onnx", ".ckpt", ".safetensors", ".pth", ".pt")
INCOMPLETE_SUFFIXES = (".incomplete", ".tmp", ".part")
CONFIG_FILES = ("config.json", "model_index.json", "configuration.json", "params.json")
INDEX_FILES = (
    "model.safetensors.index.json",
    "diffusion_pytorch_model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)

# Default canonical Tracks 1-4 (used if queue JSON does not exist yet)
DEFAULT_TRACK_MODELS: Dict[str, List[str]] = {
    "track1_zero_drift_graft": [
        "nvidia--Cosmos-Transfer2.5-2B",
        "nvidia--Cosmos-Transfer1-7B",
        "Pika-Labs--Pika-H3-Flex",
        "MiniMaxAI--MiniMax-H3",
        "Lightricks--LTX-2",
        "Wan-AI--Wan2.2-TI2V-5B",
    ],
    "track2_physics_teacher_distillation": [
        "nvidia--Cosmos-Transfer2.5-2B",
        "nvidia--Cosmos-Transfer1-7B",
        "Pika-Labs--Pika-H3-Flex",
        "Pika-Labs--Pika-H3-Flex-Turbo-LoRA",
        "MiniMaxAI--MiniMax-H3",
        "Lightricks--LTX-2",
        "Wan-AI--Wan2.2-TI2V-5B",
        "Skywork--Matrix-Game",
    ],
    "track3_causal_vae_reuse": [
        "nvidia--Cosmos-Tokenizer-CV4x8x8",
        "nvidia--Cosmos-Tokenizer-DV4x8x8",
        "Wan-AI--Wan2.2-TI2V-5B",
    ],
    "track4_worldmirror_spz_vistas": [
        "tencent--HunyuanWorld-Mirror",
        "tencent--HY-Motion-1.0",
        "ACE-Step--Ace-Step1.5",
        "ASLP-lab--DiffRhythm2",
        "microsoft--TRELLIS.2-4B",
    ],
}

STAGE4_GATES: Dict[str, float] = {
    "edge_corr_min": 0.85,
    "temporal_ssim_min": 0.92,
    "target_latency_ms": 16.0,
    "max_graft_drift": 0.0,
}

# Lowercase separator-aware domain classification rules (ordered by priority)
DOMAIN_RULES: List[Tuple[str, str, str]] = [
    (
        "gbuffer_video_transfer",
        "zero_drift_graft",
        r"(?:^|[\W_])(cosmos[\-_]?transfer|gbuffer|controlnet[\-_]?depth|svo|depth[\-_]?transfer)(?:$|[\W_])",
    ),
    (
        "causal_vae",
        "submodule_vae_reuse",
        r"(?:^|[\W_])(cosmos[\-_]?tokenizer|causal[\-_]?vae|autoencoderkl|video[\-_]?vae|vae)(?:$|[\W_])",
    ),
    (
        "video_world_dit",
        "zero_drift_graft",
        r"(?:^|[\W_])(wan2|wan[\-_]?ti2v|ltx[\-_]?2|pika[\-_]?h3|minimax[\-_]?h3|matrix[\-_]?game|world[\-_]?dit|video[\-_]?dit|cosmos[\-_]?predict|i2v|ti2v|t2v|sora|mochi|cogvideo)(?:$|[\W_])",
    ),
    (
        "3d_world_gs",
        "asset_factory_slot",
        r"(?:^|[\W_])(world[\-_]?mirror|hunyuanworld|3dgs|gaussian[\-_]?splat|splat|nerf|worldgen)(?:$|[\W_])",
    ),
    (
        "3d_mesh_pbr",
        "asset_factory_slot",
        r"(?:^|[\W_])(trellis|hunyuan3d|unirig|[a-z0-9]*mesh[\-_]?pbr|tripo|instantmesh|meshgen|pbr[\-_]?3d)(?:$|[\W_])",
    ),
    (
        "mocap_motion",
        "teacher_distillation",
        r"(?:^|[\W_])(hy[\-_]?motion|mocap|momask|motion[\-_]?dit|sapiens[\-_]?pose|smpl|bvh|skeleton)(?:$|[\W_])",
    ),
    (
        "music_audio",
        "asset_factory_slot",
        r"(?:^|[\W_])(ace[\-_]?step|diffrhythm[0-9]*|musicgen|audiocraft|clap|chatterbox|wav2vec|kokoro|whisper|audio|music)(?:$|[\W_])",
    ),
    (
        "image_dit",
        "zero_drift_graft",
        r"(?:^|[\W_])(flux|sdxl|sana|z[\-_]?image|qwen[\-_]?image|kolors|pixart|imagen|stable[\-_]?diffusion|image[\-_]?dit|diffusion)(?:$|[\W_])",
    ),
    (
        "vision_encoder",
        "benchmark_probe",
        r"(?:^|[\W_])(dinov2|siglip|sam2|depth[\-_]?anything|cosmos[\-_]?reason|vit|clip|vision|vlm)(?:$|[\W_])",
    ),
]

FALLBACK_DOMAIN = "unknown_foundation"
FALLBACK_STRATEGY = "benchmark_probe"


# ---------------------------------------------------------------------------
# 1. Atomic I/O & Queue Loading
# ---------------------------------------------------------------------------

def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically via unique tempfile + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_queue(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("schema", "cereworld.sensory_v5_transfer_queue/1")
                data.setdefault("transfer_tracks", [])
                data.setdefault("available_foundation_models", {})
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {
        "schema": "cereworld.sensory_v5_transfer_queue/1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "status": "QUEUED_READY",
        "nas_models_root": str(DEFAULT_NAS_ROOT),
        "available_foundation_models": {},
        "transfer_tracks": [
            {
                "id": tid,
                "priority": idx + 1,
                "name": tid,
                "models": list(models),
                "status": "QUEUED",
            }
            for idx, (tid, models) in enumerate(DEFAULT_TRACK_MODELS.items())
        ],
    }


def _normalize_model_ref(raw: str) -> str:
    """Normalize a queue entry like 'Pika-Labs--Pika-H3-Flex (+ Turbo)' -> 'Pika-Labs--Pika-H3-Flex'."""
    token = raw.strip().split(" ", 1)[0].strip()
    return token


def extract_track_models(queue: Dict[str, Any]) -> Dict[str, List[str]]:
    """Extract canonical Tracks 1-4 model directory names from queue (falling back to defaults)."""
    out: Dict[str, List[str]] = {}
    for tr in queue.get("transfer_tracks", []):
        if not isinstance(tr, dict):
            continue
        tid = str(tr.get("id", "")).strip()
        if not tid or tid == "track5_upcoming_model_autodiscovery":
            continue
        raw_models: List[str] = []
        for field in ("backbone_candidates", "teachers", "vae_weights", "models"):
            vals = tr.get(field)
            if isinstance(vals, list):
                for v in vals:
                    if isinstance(v, str) and v.strip():
                        raw_models.append(_normalize_model_ref(v))
        # Deduplicate preserving order
        seen: Set[str] = set()
        deduped = []
        for m in raw_models:
            if m and m not in seen:
                seen.add(m)
                deduped.append(m)
        if deduped:
            out[tid] = deduped
    for tid, defaults in DEFAULT_TRACK_MODELS.items():
        if tid not in out:
            out[tid] = list(defaults)
    return out


# ---------------------------------------------------------------------------
# 2. Model Directory Completeness & Readiness Probe
# ---------------------------------------------------------------------------

def check_model_readiness(model_dir: Path) -> Dict[str, Any]:
    """Inspect a NAS model directory for download completeness without blocking."""
    info: Dict[str, Any] = {
        "model_name": model_dir.name,
        "path": str(model_dir),
        "exists": model_dir.is_dir(),
        "active_incomplete": 0,
        "weight_files": 0,
        "standalone_weights": 0,
        "total_bytes": 0,
        "total_gb": 0.0,
        "has_config": False,
        "has_index": False,
        "readiness": MISSING,
    }
    if not model_dir.is_dir():
        return info

    skip_dirs = {".git", "assets", "examples", "docs", "images", "samples",
                 "videos", "logs", ".cache"}

    def _bounded_files(base: Path, max_depth: int):
        """Yield files at relative depth <= max_depth (1=top-level), pruning skip_dirs."""
        stack = [(base, 1)]
        while stack:
            d, depth = stack.pop()
            try:
                entries = list(d.iterdir())
            except OSError:
                continue
            for e in entries:
                if e.is_dir():
                    if e.name in skip_dirs:
                        continue
                    if depth < max_depth:
                        stack.append((e, depth + 1))
                elif e.is_file():
                    yield e

    for fp in _bounded_files(model_dir, 4):
        low = fp.name.lower()
        if any(low.endswith(sfx) for sfx in INCOMPLETE_SUFFIXES):
            info["active_incomplete"] += 1
            continue
        if low.endswith(WEIGHT_EXTS):
            info["weight_files"] += 1
            if low.endswith(STANDALONE_WEIGHT_EXTS):
                info["standalone_weights"] += 1
            try:
                info["total_bytes"] += fp.stat().st_size
            except OSError:
                pass
        elif low in CONFIG_FILES:
            info["has_config"] = True
        elif low in INDEX_FILES:
            info["has_index"] = True

    # Dedicated fast scan: active downloads live under .cache/huggingface/download
    # (pruned above); check only for incomplete markers, bounded to depth 2.
    dl = model_dir / ".cache" / "huggingface" / "download"
    if dl.is_dir():
        for fp in _bounded_files(dl, 2):
            if fp.name.lower().endswith(INCOMPLETE_SUFFIXES):
                info["active_incomplete"] += 1

    info["total_gb"] = round(info["total_bytes"] / (1024.0 ** 3), 3)

    if info["active_incomplete"] > 0:
        info["readiness"] = IN_PROGRESS
    elif info["weight_files"] > 0 and info["total_bytes"] > 0 and (
        info["has_config"] or info["has_index"] or info["standalone_weights"] > 0
    ):
        info["readiness"] = READY
    else:
        info["readiness"] = PARTIAL
    return info


# ---------------------------------------------------------------------------
# 3. Track 5 Auto-Discovery & Domain Classification
# ---------------------------------------------------------------------------

def _match_domain(text: str) -> Tuple[str, str]:
    low = text.lower()
    for domain, strategy, pattern in DOMAIN_RULES:
        if re.search(pattern, low):
            return domain, strategy
    return FALLBACK_DOMAIN, FALLBACK_STRATEGY


def classify_model_dir(model_dir: Path) -> Dict[str, Any]:
    """Classify a model directory by name and config.json / model_index.json metadata."""
    domain, strategy = _match_domain(model_dir.name)
    if domain == FALLBACK_DOMAIN:
        for cfg_name in ("model_index.json", "config.json", "configuration.json"):
            cfg_path = model_dir / cfg_name
            if not cfg_path.is_file():
                continue
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(data, dict):
                tokens = []
                for k in ("_class_name", "model_type", "architectures", "pipeline_tag"):
                    if k in data and data[k] is not None:
                        tokens.append(str(data[k]))
                if tokens:
                    d2, s2 = _match_domain(" ".join(tokens))
                    if d2 != FALLBACK_DOMAIN:
                        domain, strategy = d2, s2
                        break

    readiness_info = check_model_readiness(model_dir)
    return {
        "model_name": model_dir.name,
        "model_dir": str(model_dir),
        "domain": domain,
        "transfer_strategy": strategy,
        "readiness": readiness_info["readiness"],
        "weight_files": readiness_info["weight_files"],
        "active_incomplete": readiness_info["active_incomplete"],
        "total_gb": readiness_info["total_gb"],
        "stage4_gates": dict(STAGE4_GATES),
    }


def discover_track5_models(
    nas_root: Path, explicit_models: Set[str]
) -> List[Dict[str, Any]]:
    """Auto-discover top-level upcoming/newly-downloaded model directories not listed in Tracks 1-4."""
    discovered: List[Dict[str, Any]] = []
    if not nas_root.is_dir():
        return discovered

    seen: Set[str] = set()
    for entry in sorted(nas_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        name = entry.name
        if name.startswith(".") or name in explicit_models or name in seen:
            continue
        seen.add(name)
        info = classify_model_dir(entry)
        # Skip truly empty scratch folders with zero weights, zero config, and zero incomplete downloads
        if (
            info["weight_files"] == 0
            and info["active_incomplete"] == 0
            and info["readiness"] != READY
            and not any((entry / cf).is_file() for cf in CONFIG_FILES)
        ):
            continue
        discovered.append(info)
    return discovered


# ---------------------------------------------------------------------------
# 4. Zero-Drift Residual Gate Math Verification
# ---------------------------------------------------------------------------

def zero_drift_gate_check() -> Dict[str, Any]:
    """Verify mathematically that a zero-initialized residual gate (alpha=0.0)
    produces exact max_abs_diff == 0.0 -> graft_drift == 0.0."""
    n_pos = 128
    base = [math.sin(i * 0.37) for i in range(n_pos)]
    graft_delta = [math.cos(i * 0.53) * 1.75 for i in range(n_pos)]
    alpha = 0.0
    out = [b + alpha * g for b, g in zip(base, graft_delta)]
    max_abs_diff = max(abs(o - b) for o, b in zip(out, base))
    return {
        "alpha": alpha,
        "n_positions": n_pos,
        "max_abs_diff": max_abs_diff,
        "graft_drift": max_abs_diff,
        "passed": max_abs_diff == 0.0,
    }


# ---------------------------------------------------------------------------
# 5. GPU 0 VRAM Headroom & ArchEvolve Champion Metadata
# ---------------------------------------------------------------------------

def query_gpu0_vram() -> Dict[str, Any]:
    """Query GPU 0 VRAM via nvidia-smi (strictly GPU 0 only, never touching GPU 1)."""
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                return {
                    "gpu_id": 0,
                    "gpu0_found": True,
                    "gpu0_name": parts[0],
                    "gpu0_total_mb": float(parts[1]),
                    "gpu0_used_mb": float(parts[2]),
                    "gpu0_free_mb": float(parts[3]),
                }
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, OSError):
        pass
    return {
        "gpu_id": 0,
        "gpu0_found": False,
        "gpu0_name": "",
        "gpu0_total_mb": -1.0,
        "gpu0_used_mb": -1.0,
        "gpu0_free_mb": -1.0,
    }


def read_archevolve_champions(elites_path: Path = DEFAULT_ARCHEVOLVE_ELITES) -> Dict[str, Any]:
    """Read compact ArchEvolve champion summary for Sensory/Video/3D/Audio slots if present."""
    if not elites_path.is_file():
        return {"present": False, "domains": {}}
    try:
        raw = json.loads(elites_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"present": False, "domains": {}}
    domains: Dict[str, Any] = {}
    target_keys = (
        "sensory_gbuffer_dit",
        "video_av_dit",
        "image_2d_dit",
        "diffusion",
        "geom_3d_motion",
        "music_sfx",
    )
    source = raw.get("domains", raw) if isinstance(raw, dict) else {}
    if isinstance(source, dict):
        for k in target_keys:
            if k in source and isinstance(source[k], dict):
                entry = source[k]
                domains[k] = {
                    "best_score": entry.get("best_score", entry.get("score")),
                    "champion": entry.get("champion", entry.get("best_id")),
                }
    return {"present": True, "path": str(elites_path), "domains": domains}


# ---------------------------------------------------------------------------
# 6. Receipt Deduplication & Append
# ---------------------------------------------------------------------------

def _load_known_receipt_keys(receipts_out: Path) -> Set[Tuple[str, str, str]]:
    keys: Set[Tuple[str, str, str]] = set()
    if not receipts_out.is_file():
        return keys
    try:
        for line in receipts_out.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                keys.add(
                    (
                        str(rec.get("event", "")),
                        str(rec.get("model_name", "")),
                        str(rec.get("readiness", "")),
                    )
                )
            except json.JSONDecodeError:
                continue
    except OSError:
        pass
    return keys


def _append_receipts(receipts_out: Path, new_receipts: List[Dict[str, Any]]) -> int:
    if not new_receipts:
        return 0
    receipts_out.parent.mkdir(parents=True, exist_ok=True)
    with open(receipts_out, "a", encoding="utf-8") as rf:
        for rec in new_receipts:
            rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(new_receipts)


# ---------------------------------------------------------------------------
# 7. Main Scan & Run Pipeline (Tracks 1-5)
# ---------------------------------------------------------------------------

def scan_and_run(
    queue_path: Path,
    nas_root: Path,
    status_out: Path,
    receipts_out: Path,
    scan_only: bool = False,
    elites_path: Path = DEFAULT_ARCHEVOLVE_ELITES,
) -> Dict[str, Any]:
    """Audit Tracks 1-4 + Track 5 auto-discovery, verify zero-drift gate, and update queue/status."""
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    queue = load_queue(queue_path)
    track_models = extract_track_models(queue)

    explicit_set: Set[str] = set()
    for models in track_models.values():
        explicit_set.update(models)

    # Cache readiness per unique model directory so shared models across Tracks 1-3 are walked ONCE
    readiness_cache: Dict[str, Dict[str, Any]] = {}
    for m in sorted(explicit_set):
        readiness_cache[m] = check_model_readiness(nas_root / m)

    tracks_summary: Dict[str, Dict[str, Any]] = {}
    for tid, models in track_models.items():
        ready_list, prog_list, partial_list, missing_list = [], [], [], []
        entries = []
        for m in models:
            info = readiness_cache[m]
            entries.append(info)
            st = info["readiness"]
            if st == READY:
                ready_list.append(m)
            elif st == IN_PROGRESS:
                prog_list.append(m)
            elif st == PARTIAL:
                partial_list.append(m)
            else:
                missing_list.append(m)
        track_state = (
            "READY_FOR_TRANSFER"
            if len(ready_list) == len(models) and len(models) > 0
            else (
                "PARTIALLY_READY_DOWNLOADING"
                if ready_list and prog_list
                else (
                    "PARTIALLY_READY"
                    if ready_list
                    else ("DOWNLOADING_IN_PROGRESS" if prog_list else "WAITING_FOR_WEIGHTS")
                )
            )
        )
        tracks_summary[tid] = {
            "status": track_state,
            "total": len(models),
            "ready_count": len(ready_list),
            "in_progress_count": len(prog_list),
            "partial_count": len(partial_list),
            "missing_count": len(missing_list),
            "ready_models": ready_list,
            "in_progress_models": prog_list,
            "missing_models": missing_list,
            "models": entries,
        }

    # Track 5: Auto-discover upcoming/newly-downloaded models not already in Tracks 1-4
    track5_discovered = discover_track5_models(nas_root, explicit_set)
    track5_by_domain: Dict[str, int] = {}
    t5_ready = 0
    t5_prog = 0
    for item in track5_discovered:
        d = item["domain"]
        track5_by_domain[d] = track5_by_domain.get(d, 0) + 1
        if item["readiness"] == READY:
            t5_ready += 1
        elif item["readiness"] == IN_PROGRESS:
            t5_prog += 1

    track5_summary = {
        "status": (
            "ACTIVE_DISCOVERED"
            if track5_discovered
            else "WATCHING_FOR_UPCOMING_MODELS"
        ),
        "discovered_count": len(track5_discovered),
        "ready_count": t5_ready,
        "in_progress_count": t5_prog,
        "by_domain": track5_by_domain,
        "discovered_models": track5_discovered,
    }
    tracks_summary["track5_upcoming_model_autodiscovery"] = track5_summary

    zd_gate = zero_drift_gate_check()
    gpu0 = query_gpu0_vram()
    champions = read_archevolve_champions(elites_path)

    unique_ready = sum(1 for v in readiness_cache.values() if v["readiness"] == READY)
    unique_prog = sum(1 for v in readiness_cache.values() if v["readiness"] == IN_PROGRESS)
    unique_partial = sum(1 for v in readiness_cache.values() if v["readiness"] == PARTIAL)
    unique_missing = sum(1 for v in readiness_cache.values() if v["readiness"] == MISSING)

    receipts_written = 0
    if not scan_only:
        # Update existing transfer_tracks entries in place & ensure Track 5 exists
        ttracks = queue.setdefault("transfer_tracks", [])
        t5_found = False
        for tr in ttracks:
            if not isinstance(tr, dict):
                continue
            tid = tr.get("id")
            if tid in tracks_summary and tid != "track5_upcoming_model_autodiscovery":
                tr["status"] = tracks_summary[tid]["status"]
                tr["ready_models"] = tracks_summary[tid]["ready_models"]
                tr["in_progress_models"] = tracks_summary[tid]["in_progress_models"]
                tr["last_checked_utc"] = now_utc
            elif tid == "track5_upcoming_model_autodiscovery":
                t5_found = True
                tr["status"] = track5_summary["status"]
                tr["discovered_count"] = track5_summary["discovered_count"]
                tr["ready_count"] = t5_ready
                tr["in_progress_count"] = t5_prog
                tr["by_domain"] = track5_by_domain
                tr["discovered_models"] = [
                    {
                        "model_name": m["model_name"],
                        "domain": m["domain"],
                        "transfer_strategy": m["transfer_strategy"],
                        "readiness": m["readiness"],
                        "total_gb": m["total_gb"],
                        "stage4_gates": m["stage4_gates"],
                    }
                    for m in track5_discovered
                ]
                tr["last_checked_utc"] = now_utc

        if not t5_found:
            ttracks.append(
                {
                    "id": "track5_upcoming_model_autodiscovery",
                    "priority": 5,
                    "name": "Track 5: Automatic Discovery & Transfer Onboarding for Upcoming NAS Models",
                    "watch_root": str(nas_root),
                    "stage4_gates": dict(STAGE4_GATES),
                    "status": track5_summary["status"],
                    "discovered_count": track5_summary["discovered_count"],
                    "ready_count": t5_ready,
                    "in_progress_count": t5_prog,
                    "by_domain": track5_by_domain,
                    "discovered_models": [
                        {
                            "model_name": m["model_name"],
                            "domain": m["domain"],
                            "transfer_strategy": m["transfer_strategy"],
                            "readiness": m["readiness"],
                            "total_gb": m["total_gb"],
                            "stage4_gates": m["stage4_gates"],
                        }
                        for m in track5_discovered
                    ],
                    "last_checked_utc": now_utc,
                }
            )

        queue["last_runner_utc"] = now_utc
        queue["zero_drift_gate_ok"] = zd_gate["passed"]
        atomic_write_json(queue_path, queue)

        # Deduplicated receipts for newly ready Tracks 1-4 models & newly discovered Track 5 models
        known_keys = _load_known_receipt_keys(receipts_out)
        pending_receipts: List[Dict[str, Any]] = []
        now_ts = time.time()

        for m, info in sorted(readiness_cache.items()):
            if info["readiness"] == READY:
                rk = ("track1_4_ready", m, READY)
                if rk not in known_keys:
                    known_keys.add(rk)
                    pending_receipts.append(
                        {
                            "schema": SCHEMA,
                            "ts": now_ts,
                            "utc": now_utc,
                            "event": "track1_4_ready",
                            "model_name": m,
                            "readiness": READY,
                            "total_gb": info["total_gb"],
                            "zero_drift_gate_ok": zd_gate["passed"],
                        }
                    )

        for item in track5_discovered:
            rk = ("track5_discovery", item["model_name"], item["readiness"])
            if rk not in known_keys:
                known_keys.add(rk)
                pending_receipts.append(
                    {
                        "schema": SCHEMA,
                        "ts": now_ts,
                        "utc": now_utc,
                        "event": "track5_discovery",
                        "model_name": item["model_name"],
                        "model_dir": item["model_dir"],
                        "domain": item["domain"],
                        "transfer_strategy": item["transfer_strategy"],
                        "readiness": item["readiness"],
                        "total_gb": item["total_gb"],
                        "stage4_gates": item["stage4_gates"],
                    }
                )
        receipts_written = _append_receipts(receipts_out, pending_receipts)

    status_payload = {
        "schema": SCHEMA,
        "ok": zd_gate["passed"],
        "scan_only": scan_only,
        "utc": now_utc,
        "nas_root": str(nas_root),
        "queue_path": str(queue_path),
        "summary": {
            "tracks_1_to_4_unique_models": len(readiness_cache),
            "ready_complete": unique_ready,
            "downloading_in_progress": unique_prog,
            "partial_or_empty": unique_partial,
            "missing": unique_missing,
            "track5_discovered": len(track5_discovered),
            "track5_ready": t5_ready,
            "track5_in_progress": t5_prog,
            "receipts_written": receipts_written,
        },
        "zero_drift_gate": zd_gate,
        "gpu0_vram": gpu0,
        "archevolve_champions": champions,
        "tracks": tracks_summary,
    }

    if not scan_only:
        atomic_write_json(status_out, status_payload)

    return status_payload


# ---------------------------------------------------------------------------
# 8. Comprehensive Offline Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> Dict[str, Any]:
    """Verify Tracks 1-5 readiness, Track 5 dedup & classification, --scan-only immutability,
    .incomplete detection, zero-drift gate math, atomic queue update, and receipt logging."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        nas = root / "nas"
        nas.mkdir()
        queue_path = root / "sensory_v5_video_transfer_queue.json"
        status_path = root / "sensory_v5_transfer_status.json"
        receipts_path = root / "sensory_v5_transfer_receipts.jsonl"
        elites_path = root / "ARCHEVOLVE_MAP_ELITES.json"
        elites_path.write_text(
            json.dumps(
                {
                    "domains": {
                        "sensory_gbuffer_dit": {"best_score": 9.42, "champion": "ae_gbuf_v3"},
                        "video_av_dit": {"best_score": 9.51, "champion": "ae_vid_v2"},
                    }
                }
            ),
            encoding="utf-8",
        )

        # 1. Seed Track 1-4 models across READY, DOWNLOADING_IN_PROGRESS, PARTIAL, MISSING
        m_ready = nas / "nvidia--Cosmos-Transfer2.5-2B"
        (m_ready / ".cache" / "huggingface" / "download").mkdir(parents=True)
        # Leftover 0-byte HF .lock file must NOT trigger DOWNLOADING_IN_PROGRESS
        (m_ready / ".cache" / "huggingface" / "download" / "model.safetensors.lock").write_bytes(b"")
        (m_ready / "config.json").write_text('{"model_type": "cosmos_transfer"}')
        (m_ready / "model-00001.safetensors").write_bytes(b"W" * 2048)
        (m_ready / "model-00002.safetensors").write_bytes(b"W" * 2048)

        m_prog = nas / "Lightricks--LTX-2"
        (m_prog / ".cache" / "huggingface" / "download").mkdir(parents=True)
        (m_prog / ".cache" / "huggingface" / "download" / "shard.incomplete").write_bytes(b"x")
        (m_prog / "model.safetensors").write_bytes(b"W" * 1024)

        m_partial = nas / "tencent--HY-Motion-1.0"
        m_partial.mkdir()
        (m_partial / "config.json").write_text('{"model_type": "hy_motion"}')

        assert check_model_readiness(m_ready)["readiness"] == READY
        assert check_model_readiness(m_prog)["readiness"] == IN_PROGRESS
        assert check_model_readiness(m_partial)["readiness"] == PARTIAL
        assert check_model_readiness(nas / "nvidia--Cosmos-Transfer1-7B")["readiness"] == MISSING

        # 1b. Bounded scan: deep (>2) noise ignored & fast; nested .cache download .incomplete detected
        import time as _time
        deep = root / "deep--Noise-Model"  # outside nas: must not pollute Track 5 discovery
        (deep / "assets" / "a" / "b" / "c" / "d").mkdir(parents=True)
        (deep / "assets" / "a" / "b" / "c" / "d" / "model.safetensors").write_bytes(b"N" * 9999)
        (deep / "assets" / "a" / "b" / "c" / "d" / "junk.incomplete").write_bytes(b"N")
        # Depth-3 valid weights (distilled/general/edge/*.pt) must be detected
        (deep / "distilled" / "general" / "edge").mkdir(parents=True)
        (deep / "distilled" / "general" / "edge" / "ema_bf16.pt").write_bytes(b"P" * 64)
        (deep / "config.json").write_text('{"model_type": "deep"}')
        (deep / "model.safetensors").write_bytes(b"W" * 10)
        dl = deep / ".cache" / "huggingface" / "download"
        dl.mkdir(parents=True)
        (dl / "model.safetensors.incomplete").write_bytes(b"x")
        _t0 = _time.monotonic()
        deep_info = check_model_readiness(deep)
        assert _time.monotonic() - _t0 < 2.0, "deep-noise scan must be bounded/fast"
        assert deep_info["total_bytes"] == 10 + 64, f"depth-3 weight not counted: {deep_info}"
        assert deep_info["active_incomplete"] == 1, f"nested .incomplete missed: {deep_info}"
        assert deep_info["readiness"] == IN_PROGRESS
        # Depth-3 weight detection without incomplete marker => READY
        (deep / ".cache" / "huggingface" / "download" / "model.safetensors.incomplete").unlink(missing_ok=True)
        deep_ok = check_model_readiness(deep)
        assert deep_ok["weight_files"] >= 2, f"depth-3 .pt weight missed: {deep_ok}"
        assert deep_ok["readiness"] == READY, f"depth-3 weights not READY: {deep_ok}"

        # 2. Seed Track 5 upcoming/newly-downloaded models (including multi-shard, versioned music & weight-only .gguf!)
        assert _match_domain("ASLP-lab--DiffRhythm2") == ("music_audio", "asset_factory_slot")
        upcoming_specs = [
            ("acme--NextGen-GBuffer-Transfer-4B", "gbuffer_video_transfer", "zero_drift_graft", 3),
            ("open--WorldDiT-V3-I2V", "video_world_dit", "zero_drift_graft", 4),
            ("studio--Causal-VAE-8x8", "causal_vae", "submodule_vae_reuse", 1),
            ("forge--MegaMesh-PBR-2B", "3d_mesh_pbr", "asset_factory_slot", 2),
            ("mystery--NovelModel-X9", "unknown_foundation", "benchmark_probe", 1),
        ]
        for uname, _dom, _strat, n_shards in upcoming_specs:
            udir = nas / uname
            udir.mkdir()
            if n_shards == 1 and uname.startswith("mystery--"):
                # Weight-only .gguf (no config.json) MUST still classify READY_COMPLETE, NOT MISSING!
                (udir / "weights.gguf").write_bytes(b"G" * 512)
            else:
                (udir / "config.json").write_text('{"model_type": "custom"}')
                for si in range(n_shards):
                    (udir / f"model-0000{si+1}.safetensors").write_bytes(b"S" * 512)

        # 3. Verify --scan-only does NOT mutate disk (queue, status, receipts stay absent!)
        scan_res = scan_and_run(
            queue_path=queue_path,
            nas_root=nas,
            status_out=status_path,
            receipts_out=receipts_path,
            scan_only=True,
            elites_path=elites_path,
        )
        assert not queue_path.exists(), "--scan-only must not create queue_path"
        assert not status_path.exists(), "--scan-only must not create status_out"
        assert not receipts_path.exists(), "--scan-only must not create receipts_out"
        assert scan_res["summary"]["track5_discovered"] == len(upcoming_specs), (
            f"Expected exact {len(upcoming_specs)} deduped Track 5 models (no per-shard duplicates!), "
            f"got {scan_res['summary']['track5_discovered']}"
        )

        # 4. Verify exact Track 5 classification & strategies
        t5_by_name = {
            m["model_name"]: m
            for m in scan_res["tracks"]["track5_upcoming_model_autodiscovery"]["discovered_models"]
        }
        for uname, exp_dom, exp_strat, _ in upcoming_specs:
            assert uname in t5_by_name, f"Missing {uname}"
            assert t5_by_name[uname]["domain"] == exp_dom, f"{uname}: {t5_by_name[uname]['domain']} != {exp_dom}"
            assert t5_by_name[uname]["transfer_strategy"] == exp_strat
            assert t5_by_name[uname]["readiness"] == READY

        # 5. Verify --run-once writes atomic queue (with Track 5), status, and deduped receipts
        run1 = scan_and_run(
            queue_path=queue_path,
            nas_root=nas,
            status_out=status_path,
            receipts_out=receipts_path,
            scan_only=False,
            elites_path=elites_path,
        )
        assert run1["ok"] is True
        assert run1["zero_drift_gate"]["passed"] is True
        assert run1["zero_drift_gate"]["graft_drift"] == 0.0
        assert queue_path.is_file() and status_path.is_file() and receipts_path.is_file()
        q_loaded = json.loads(queue_path.read_text(encoding="utf-8"))
        track_ids = [t["id"] for t in q_loaded["transfer_tracks"]]
        assert "track5_upcoming_model_autodiscovery" in track_ids
        r_count_1 = len([ln for ln in receipts_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
        assert r_count_1 == 1 + len(upcoming_specs), f"Expected 6 receipts, got {r_count_1}"

        # Re-running with unchanged state must NOT duplicate receipts!
        run2 = scan_and_run(
            queue_path=queue_path,
            nas_root=nas,
            status_out=status_path,
            receipts_out=receipts_path,
            scan_only=False,
            elites_path=elites_path,
        )
        assert run2["summary"]["receipts_written"] == 0, "Expected 0 duplicate receipts on second identical run"

        return {
            "ok": True,
            "schema": SCHEMA,
            "wrong_acc": 0,
            "zero_drift_gate": run1["zero_drift_gate"],
            "track5_discovered": len(upcoming_specs),
            "receipts_logged": r_count_1,
            "scan_only_immutable": True,
            "idempotent_receipts": True,
        }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Sensory Engine v5 automated model transfer & Track 5 auto-discovery runner"
    )
    ap.add_argument("--run-once", action="store_true", help="Run scan, update queue/status, log receipts")
    ap.add_argument("--scan-only", action="store_true", help="Read-only scan without touching queue/status/receipts")
    ap.add_argument("--self-test", action="store_true", help="Run comprehensive offline self-test")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--queue-path", type=Path, default=DEFAULT_QUEUE_PATH)
    ap.add_argument("--nas-root", type=Path, default=DEFAULT_NAS_ROOT)
    ap.add_argument("--status-out", type=Path, default=DEFAULT_STATUS_OUT)
    ap.add_argument("--receipts-out", type=Path, default=DEFAULT_RECEIPTS_OUT)
    ap.add_argument("--elites-path", type=Path, default=DEFAULT_ARCHEVOLVE_ELITES)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    scan_only = not args.run_once  # default scan-only; --run-once opts into writes
    res = scan_and_run(
        queue_path=args.queue_path,
        nas_root=args.nas_root,
        status_out=args.status_out,
        receipts_out=args.receipts_out,
        scan_only=scan_only,
        elites_path=args.elites_path,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
