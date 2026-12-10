#!/usr/bin/env python3
"""Frontier Capability Atlas — inventories the NAS frontier-model estate and maps every
model to concrete capabilities in the 3-Bucket Neuro-Symbolic Taxonomy.

Pure Python stdlib, CPU-only. READ-ONLY against the NAS: never downloads, never mutates,
never writes into any frozen baseline.  Refuses GPU 1 / forbidden host strings in any
--device argument and refuses to write frozen baseline filenames.

Buckets:
  bucket1_compile_to_code      deterministic capabilities -> exact Rust/Python/CUDA/SQLite
                               or TKG-oracle code (1000x faster, WrongAcc==0, zero drift)
  bucket2_hybrid_engine_neural frozen pretrained encoder/codec towers + deterministic
                               engine + thin neural policy/projector
  bucket3_distill_or_graft     frontier reasoning/planning/arch/creative capabilities
                               distilled or weight-grafted into Qwen4-35B-A3B 288E (CereSynth)
                               / Nemo++ / Cere OmniWorld-300M

Usage:
  python3 frontier_capability_inventory.py --self-test
  python3 frontier_capability_inventory.py --write --out-dir /var/lib/axon-forge/telemetry
  python3 frontier_capability_inventory.py --models-root /mnt/nas/Models/hf-research
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

SCHEMA = "cere.frontier_capability_atlas/v1"
ATLAS_JSON_NAME = "FRONTIER_CAPABILITY_ATLAS.json"
ATLAS_MD_NAME = "FRONTIER_CAPABILITY_ATLAS.md"

# ── Safety constants ──────────────────────────────────────────────────────────
FORBIDDEN_GPU1_TOKENS = (
    "cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "gpu-1", "prod-t4", "cuda1",
)
FORBIDDEN_WRITE_PATHS = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)
DEFAULT_MODELS_ROOT = Path("/mnt/nas/Models/hf-research")
DEFAULT_KG_DIR = Path("/mnt/nas/Models/cere-intelligence-library/knowledge_graph")

# Bucket-3 graft target models
GRAFT_TARGETS = ("CereSynth", "Nemo++", "Cere OmniWorld-300M")

# Same-family reuse families for direct_weight_graft vs offline_trajectory_distill
QWEN_FAMILY_TOKENS = ("qwen3.5", "qwen35", "qwen4", "qwen3")

# ── Capability signatures (ordered; first match wins) ────────────────────────
# Each entry: (name, priority, bucket, domain, capability dict builder)
CAPABILITY_SIGNATURES: list[tuple[str, int]] = [
    # ── Bucket 3 teachers (checked first: frontier reasoning/planning) ──
    ("ui-mate", 10), ("ui-tars", 10), ("showui", 10), ("omniparser", 10),
    ("cosmos-reason", 10), ("gr00t", 10), ("realtime-venus", 10),
    ("diffusiongemma", 10), ("kimi-k2.7-code", 10), ("deepseek-math", 10),
    # ── Bucket 2 frozen towers ──
    ("dinov2", 20), ("sam2", 20), ("depth-anything", 20), ("vggt", 20),
    ("vjepa2", 20), ("encodec", 20), ("clap", 20), ("kokoro", 20),
    ("mmaudio", 20), ("whisper", 20), ("parakeet", 20), ("audiost-10-10", 20),
    ("chatterbox", 20), ("emo_1b14b", 20), ("trellis", 20), ("hunyuan3d", 20),
    ("unirig", 20), ("controlnet-depth", 20), ("newton", 20),
    # ── Bucket 1 deterministic oracles ──
    ("gpt-oss", 30),
    # ── Bucket 3 frontier LLMs (default reasoning tier) ──
    ("llm", 90),
]

BUCKET1_TARGET_CONSUMERS = ("micode", "cered", "omniworld", "tkg_oracle")
DOMAINS = (
    "llm_coding_math", "ui_ux_gui", "world_physics_3d",
    "vision_perception", "audio_voice_sense", "multimodal_omni",
)


def assert_gpu0_only(target: str) -> None:
    """Raise ValueError if target names GPU 1 / GPU-1 production endpoint."""
    low = str(target).lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"frontier_capability_inventory refuses GPU 1 reference: {target!r}")
    if "cuda" in low and ":" in low:
        tail = low.split("cuda:")[-1]
        digits = ""
        for ch in tail:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits and int(digits) != 0:
            raise ValueError(f"frontier_capability_inventory refuses non-zero CUDA device: {target!r}")


def _check_forbidden_write(path: Path) -> None:
    name = Path(path).name
    if name in FORBIDDEN_WRITE_PATHS:
        raise ValueError(f"frontier_capability_inventory refuses to write frozen baseline: {name!r}")


def _atomic_write_text(path: Path, text: str) -> None:
    _check_forbidden_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _sha256_of_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _resolve_bucket1_status(ticket: dict[str, Any], omniworld_dir: Path) -> tuple[str, str]:
    """Check real on-disk compiled-oracle files to determine ticket closure status.

    Returns (status, compiled_oracle_name) where status is 'COMPILED' or 'OPEN'.
    """
    consumer = ticket.get("target_consumer", "")
    actionable = (ticket.get("actionable_ticket") or "").lower()

    if consumer == "tkg_oracle" and (
        (omniworld_dir / "cere_decode_mask_and_router_oracle.py").is_file()
        and (omniworld_dir / "cere_formal_proof_verifier.py").is_file()
        and (omniworld_dir / "cere_tkg_optimizer_rsi.py").is_file()
    ):
        return (
            "COMPILED",
            "cere_decode_mask_and_router_oracle.py + cere_formal_proof_verifier.py + cere_tkg_optimizer_rsi.py",
        )

    if "entropy gate" in actionable and (omniworld_dir / "cere_decode_mask_and_router_oracle.py").is_file():
        return ("COMPILED", "cere_decode_mask_and_router_oracle.py")

    if "swa mask" in actionable and (omniworld_dir / "cere_decode_mask_and_router_oracle.py").is_file():
        return ("COMPILED", "cere_decode_mask_and_router_oracle.py")

    if "codec boundary" in actionable and (omniworld_dir / "cere_codec_boundary_oracle.py").is_file():
        return ("COMPILED", "cere_codec_boundary_oracle.py")

    return ("OPEN", "")


def _load_config(model_dir: Path) -> dict[str, Any] | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None  # e.g. git-checkout dirs (OmniParser) or non-HF layouts (TRELLIS)


def _iter_leaf_dicts(obj: Any, depth: int = 0) -> "list[dict[str, Any]]":
    """Yield every dict nested up to depth 3 inside a config (text_config, audio_config, ...)."""
    out: list[dict[str, Any]] = []
    if depth > 3:
        return out
    if isinstance(obj, dict):
        out.append(obj)
        for v in obj.values():
            out.extend(_iter_leaf_dicts(v, depth + 1))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_iter_leaf_dicts(v, depth + 1))
    return out


def inspect_model_config(model_dir: Path) -> dict[str, Any]:
    """Pull the capability-relevant fields out of config.json (flat + nested configs)."""
    cfg = _load_config(model_dir)
    info: dict[str, Any] = {
        "model_type": None, "architectures": None, "hidden_size": None,
        "num_hidden_layers": None, "num_local_experts": None, "vocab_size": None,
        "has_vision_config": False, "has_audio_config": False, "config_present": cfg is not None,
    }
    if cfg is None:
        return info
    leaves = _iter_leaf_dicts(cfg)
    for d in leaves:
        if info["model_type"] is None and "model_type" in d:
            info["model_type"] = str(d["model_type"])
        if info["architectures"] is None and isinstance(d.get("architectures"), list):
            info["architectures"] = d["architectures"]
        for key in ("hidden_size", "num_hidden_layers", "num_local_experts", "vocab_size"):
            if info[key] is None and isinstance(d.get(key), int):
                info[key] = d[key]
        if isinstance(d.get("vision_config"), dict):
            info["has_vision_config"] = True
        if isinstance(d.get("audio_config"), dict):
            info["has_audio_config"] = True
        if "embed_dim" in d and info["hidden_size"] is None:
            info["hidden_size"] = d["embed_dim"]
        # audio towers: istftnet (Kokoro) / n_mels / d_model (whisper)
        if "n_mels" in d and info["hidden_size"] is None:
            info["hidden_size"] = d.get("n_mels")
        if "d_model" in d and info["hidden_size"] is None:
            info["hidden_size"] = d["d_model"]
    return info


# ── Domain + capability mapping ───────────────────────────────────────────────
def _match_signature(text: str) -> str:
    for name, _prio in CAPABILITY_SIGNATURES:
        if name in text:
            return name
    return "unknown"


def _bucket_for(sig: str, prio: int) -> str:
    if prio <= 10:
        return "bucket3_distill_or_graft"
    if prio == 20:
        return "bucket2_hybrid_engine_neural"
    if prio == 30:
        return "bucket1_compile_to_code"
    return "bucket3_distill_or_graft"


def classify_model(model_dir_name: str, cfg: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Map a model dir to its primary domain + its classified capability list."""
    org, _, rest = model_dir_name.partition("--")
    name_l = model_dir_name.lower()
    mt = (cfg.get("model_type") or "").lower()
    archs = " ".join(a.lower() for a in (cfg.get("architectures") or []))
    blob = f"{name_l} {mt} {archs}"
    sig = _match_signature(blob)
    prio = 90
    for n, p in CAPABILITY_SIGNATURES:
        if n == sig:
            prio = p
            break
    bucket = _bucket_for(sig, prio)

    # ── Domain mapping ────────────────────────────────────────────────────────
    domain = "llm_coding_math"
    if sig in ("ui-mate", "ui-tars", "showui", "realtime-venus", "omniparser"):
        domain = "ui_ux_gui"
    elif sig in ("newton", "gr00t", "cosmos-reason"):
        domain = "world_physics_3d"
    elif sig in ("dinov2", "sam2", "depth-anything", "vggt", "vjepa2", "trellis", "hunyuan3d",
                 "unirig", "controlnet-depth"):
        domain = "vision_perception"
    elif sig in ("encodec", "kokoro", "mmaudio", "clap", "whisper", "parakeet",
                 "audiost-10-10", "chatterbox", "emo_1b14b"):
        domain = "audio_voice_sense"
    elif any(t in name_l for t in ("realtime-venus", "qwen2.5-omni", "moshiko")):
        domain = "multimodal_omni"
    elif any(t in name_l for t in ("omniparser", "showui", "ui-mate", "ui-tars")):
        domain = "ui_ux_gui"
    elif any(t in name_l for t in ("newton", "gr00t", "cosmos-reason", "vjepa")):
        domain = "world_physics_3d"
    elif any(t in name_l for t in ("trellis", "hunyuan3d", "unirig", "dinov2", "sam2",
                                    "depth-anything", "vggt")):
        domain = "vision_perception"
    elif any(t in name_l for t in ("encodec", "kokoro", "mmaudio", "whisper", "parakeet",
                                    "clap", "chatterbox", "audiost", "emo_")):
        domain = "audio_voice_sense"

    # Modality flags for capability enrichment (vision/audio towers present).
    vision = cfg.get("has_vision_config") or any(
        t in name_l for t in ("omniparser", "dinov2", "sam2", "vggt", "vjepa", "depth-anything",
                               "showui", "ui-mate", "ui-tars", "trellis", "hunyuan3d",
                               "controlnet-depth", "unirig", "gr00t", "cosmos-reason"))
    audio = cfg.get("has_audio_config") or any(
        t in name_l for t in ("encodec", "kokoro", "mmaudio", "whisper", "parakeet", "clap",
                               "chatterbox", "audiost", "emo_"))

    # ── Capability entries ────────────────────────────────────────────────────
    caps = _build_capabilities(model_dir_name, sig, bucket, domain, cfg, vision, audio)
    return domain, caps


def _bucket3_entry(model: str, capability: str, strategy: str, target: str) -> dict[str, Any]:
    reuse = "direct_weight_graft" if strategy == "direct_weight_graft" else "offline_trajectory_distill"
    return {
        "model": model,
        "capability": capability,
        "bucket": "bucket3_distill_or_graft",
        "reuse_strategy": reuse,
        "graft_target": target,
    }


def _build_capabilities(model_dir_name: str, sig: str, bucket: str,
                        domain: str, cfg: dict[str, Any],
                        vision: bool, audio: bool) -> list[dict[str, Any]]:
    caps: list[dict[str, Any]] = []
    hidden = cfg.get("hidden_size")
    n_experts = cfg.get("num_local_experts")

    # ── Bucket 3 teachers ─────────────────────────────────────────────────────
    if sig in ("ui-mate", "ui-tars", "showui", "realtime-venus"):
        same_family = is_qwen_family(model_dir_name, cfg)  # UI-Mate is Qwen4-family (config model_type)
        strategy = "direct_weight_graft" if same_family else "offline_trajectory_distill"
        caps.append(_bucket3_entry(
            model_dir_name, "GUI grounding / action prediction (screenshot -> tap/type/swipe plan)",
            strategy, "CereSynth" if strategy == "direct_weight_graft" else "Nemo++"))
    elif sig == "omniparser":
        caps.append({
            "model": model_dir_name,
            "capability": "screenshot -> structured icon/box parsing",
            "bucket": "bucket2_hybrid_engine_neural",
            "engine": "Playwright DOM cross-check",
            "policy": "frozen OmniParser-v2.0 YOLO/CLIP towers",
        })
    elif sig == "cosmos-reason":
        caps.append(_bucket3_entry(model_dir_name,
            "physical-common-sense reasoning over video/world scenes",
            "offline_trajectory_distill", "Cere OmniWorld-300M"))
    elif sig == "gr00t":
        caps.append(_bucket3_entry(model_dir_name,
            "robot manipulation trajectory planning",
            "offline_trajectory_distill", "Cere OmniWorld-300M"))
    elif sig == "diffusiongemma":
        caps.append(_bucket3_entry(model_dir_name,
            "diffusion-based text/image generation reasoning",
            "offline_trajectory_distill", "Nemo++"))
    elif sig == "kimi-k2.7-code":
        caps.append(_bucket3_entry(model_dir_name,
            "long-horizon agentic coding / repo-scale refactoring",
            "offline_trajectory_distill", "CereSynth"))
    elif sig == "deepseek-math":
        caps.append(_bucket3_entry(model_dir_name,
            "competition-grade symbolic math proof chains",
            "offline_trajectory_distill", "CereSynth"))
    # ── Bucket 2 frozen towers ────────────────────────────────────────────────
    elif sig in ("dinov2", "sam2", "depth-anything", "vggt", "vjepa2"):
        tower_desc = {
            "dinov2": "DINOv2 frozen visual tower + deterministic SLAM/pose engine",
            "sam2": "SAM2.1 frozen segmentation tower + deterministic geometry engine",
            "depth-anything": "Depth-Anything-V2 frozen depth tower + metric fusion engine",
            "vggt": "VGGT frozen 3D-grounded tower + deterministic scene-graph engine",
            "vjepa2": "V-JEPA2 frozen video tower + deterministic planner/policy head",
        }[sig]
        caps.append({
            "model": model_dir_name,
            "capability": "frozen visual/video representation tower",
            "bucket": "bucket2_hybrid_engine_neural",
            "engine": tower_desc,
            "hidden_size": hidden,
        })
    elif sig in ("encodec", "kokoro", "mmaudio", "clap"):
        tower_desc = {
            "encodec": "EnCodec-24kHz frozen neural codec + deterministic DSP resample/limiter",
            "kokoro": "Kokoro-82M frozen TTS tower + deterministic phoneme aligner",
            "mmaudio": "MMAudio frozen audio-generation tower + deterministic sync engine",
            "clap": "CLAP frozen audio-embedding tower + deterministic retrieval engine",
        }[sig]
        caps.append({
            "model": model_dir_name,
            "capability": "frozen audio codec / voice tower",
            "bucket": "bucket2_hybrid_engine_neural",
            "engine": tower_desc,
            "hidden_size": hidden,
        })
    elif sig in ("whisper", "parakeet", "audiost-10-10", "chatterbox", "emo_1b14b"):
        caps.append({
            "model": model_dir_name,
            "capability": "frozen ASR/voice tower (deterministic transcript oracle downstream)",
            "bucket": "bucket2_hybrid_engine_neural",
            "engine": f"frozen {sig} tower + exact text-normalization oracle",
        })
    elif sig in ("trellis", "hunyuan3d", "unirig", "controlnet-depth"):
        caps.append({
            "model": model_dir_name,
            "capability": "3D asset/rig generation tower feeding deterministic voxel/mesh engine",
            "bucket": "bucket2_hybrid_engine_neural",
            "engine": f"frozen {sig} tower + deterministic USD/voxel validator",
        })
    elif sig == "newton":
        caps.append({
            "model": model_dir_name,
            "capability": "differentiable rigid-body simulation",
            "bucket": "bucket2_hybrid_engine_neural",
            "engine": "newton-physics solver + thin neural planner/projector",
        })
    # ── Bucket 1 deterministic compilation targets ────────────────────────────
    elif sig == "gpt-oss":
        caps.append({
            "model": model_dir_name,
            "capability": "interleaved sliding-window attention decode + router/parity replay",
            "bucket": "bucket1_compile_to_code",
            "target_consumer": "cered",
            "actionable_ticket": "compile gpt-oss SWA mask + expert-router parity into CUDA/C++ oracle",
        })
    # ── Bucket 3 frontier LLMs (reasoning/planning teachers) ──────────────────
    elif bucket == "bucket3_distill_or_graft" and sig == "llm":
        strategy = "direct_weight_graft" if is_qwen_family(model_dir_name, cfg) else "offline_trajectory_distill"
        caps.append(_bucket3_entry(model_dir_name,
            "frontier reasoning / planning / architecture capability",
            strategy, "CereSynth"))
    # ── Fallback ──────────────────────────────────────────────────────────────
    if not caps:
        caps.append({
            "model": model_dir_name,
            "capability": f"unclassified frontier model (model_type={cfg.get('model_type') or 'unknown'})",
            "bucket": "bucket3_distill_or_graft",
            "reuse_strategy": "offline_trajectory_distill",
            "graft_target": "CereSynth",
        })

    # Universal Bucket-1 capabilities for every text LLM (grammar decode, TKG lookup, SMT)
    is_llm = cfg.get("vocab_size") is not None or "ForCausalLM" in " ".join(cfg.get("architectures") or [])
    if is_llm and bucket != "bucket1_compile_to_code":
        caps.append({
            "model": model_dir_name,
            "capability": "grammar/vocab-mask constrained decoding + TKG factual lookup + exact SMT/symbolic check",
            "bucket": "bucket1_compile_to_code",
            "target_consumer": "tkg_oracle",
            "actionable_ticket": "compile deterministic decode-mask + TKG lookup + SMT verifier to SQLite/Rust oracle",
        })
    if vision and n_experts:
        caps.append({
            "model": model_dir_name,
            "capability": "MoE routing entropy / expert-collapse invariant check",
            "bucket": "bucket1_compile_to_code",
            "target_consumer": "micode",
            "actionable_ticket": "compile expert-routing entropy gate to exact Rust/SQLite invariant checker",
        })
    if audio:
        caps.append({
            "model": model_dir_name,
            "capability": "codec spectral-boundary / sample-exact resample verification",
            "bucket": "bucket1_compile_to_code",
            "target_consumer": "cered",
            "actionable_ticket": "compile codec boundary spec to exact Python/CUDA golden oracle",
        })
    return caps


def model_dir_name_lower_is_qwen(model_dir_name: str) -> bool:
    low = model_dir_name.lower()
    return any(tok in low for tok in QWEN_FAMILY_TOKENS)


def is_qwen_family(model_dir_name: str, cfg: dict[str, Any]) -> bool:
    """Same-family check: Qwen lineage via dir name OR config model_type/architectures."""
    if model_dir_name_lower_is_qwen(model_dir_name):
        return True
    mt = (cfg.get("model_type") or "").lower()
    archs = " ".join(a.lower() for a in (cfg.get("architectures") or []))
    return any(tok in mt or tok in archs for tok in QWEN_FAMILY_TOKENS)


# ── Profile / audit matching ──────────────────────────────────────────────────
def collect_profile_stems(profiles_dir: Path) -> dict[str, dict[str, str]]:
    """stem -> {audit_status, checkpoint_dir} for every audited profile in profiles_dir."""
    stems: dict[str, dict[str, str]] = {}
    if not profiles_dir.is_dir():
        return stems
    for audit_path in sorted(profiles_dir.glob("*.audit.json")):
        stem = audit_path.name[: -len(".audit.json")]
        checkpoint_dir = ""
        try:
            data = json.loads(audit_path.read_text(encoding="utf-8"))
            checkpoint_dir = str(data.get("checkpoint_dir") or "")
        except (json.JSONDecodeError, OSError):
            pass
        stems[stem] = {"audit_status": "audited", "checkpoint_dir": checkpoint_dir,
                       "audit_path": str(audit_path)}
    return stems


def _norm_dir_name(name: str) -> str:
    # "Qwen--Qwen4-35B-A3B" -> "qwen--qwen4-35b-a3b"
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).replace("--", "-")


def match_audit_status(model_dir_name: str, stems: dict[str, dict[str, str]]) -> tuple[str, str | None]:
    """Match an org--name dir against audited profile stems.

    Strategy 1: audit JSON's checkpoint_dir basename matches the dir name.
    Strategy 2: profile stem equals normalized dir-name tail (org--name -> name).
    """
    for stem, meta in stems.items():
        if meta.get("checkpoint_dir") and Path(meta["checkpoint_dir"]).name == model_dir_name:
            return "audited", stem
    tail = model_dir_name.partition("--")[2]
    nt = _norm_dir_name(tail)
    if nt:
        for stem in stems:
            if nt == _norm_dir_name(stem):
                return "audited", stem
    # Fuzzy: stem is a prefix of the normalized tail (e.g. kimi-linear-48b <-> kimi-linear-48b-a3b-instruct)
    for stem in stems:
        ns = _norm_dir_name(stem)
        if ns and (nt.startswith(ns + "-") or ns.startswith(nt + "-")):
            return "audited", stem
    return "unaudited", None


# ── TKG oracle inventory ──────────────────────────────────────────────────────
def inventory_tkg_oracles(kg_dir: Path) -> list[dict[str, Any]]:
    """Inventory deterministic SQLite/native TKG oracles (read-only)."""
    oracles: list[dict[str, Any]] = []
    if not kg_dir.is_dir():
        return oracles
    for p in sorted(kg_dir.iterdir()):
        if not p.is_file():
            continue
        rec: dict[str, Any] = {"name": p.name, "path": str(p)}
        if p.suffix == ".sqlite":
            rec["kind"] = "sqlite_tkg_oracle"
            rec["size_bytes"] = p.stat().st_size
            rec["table_count"] = 0
            rec["claim_count"] = None
            try:
                con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
                try:
                    tabs = [r[0] for r in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
                    rec["table_count"] = len(tabs)
                    rec["tables"] = tabs[:12]
                    if "knowledge_assets" in tabs:
                        rec["claim_count"] = int(con.execute(
                            "SELECT count(*) FROM knowledge_assets").fetchone()[0])
                    elif "claims" in tabs:
                        rec["claim_count"] = int(con.execute(
                            "SELECT count(*) FROM claims").fetchone()[0])
                finally:
                    con.close()
            except sqlite3.Error:
                rec["error"] = "sqlite read failed"
        elif p.name.endswith("_manifest.json"):
            rec["kind"] = "tkg_manifest"
            rec["size_bytes"] = p.stat().st_size
        elif p.suffix == ".so":
            rec["kind"] = "native_tkg_library"
            rec["size_bytes"] = p.stat().st_size
        elif p.suffix == ".json":
            rec["kind"] = "tkg_mount_manifest"
            rec["size_bytes"] = p.stat().st_size
        else:
            continue
        oracles.append(rec)
    return oracles


# ── Scanner ───────────────────────────────────────────────────────────────────
def scan_forest(models_root: Path, profiles_dir: Path, kg_dir: Path,
                extra_root: Path | None = None) -> dict[str, Any]:
    """Scan every org--name model dir + extra_root dataset dirs; build the atlas dict."""
    if not models_root.is_dir():
        raise FileNotFoundError(f"models root not found: {models_root}")
    stems = collect_profile_stems(profiles_dir)

    model_entries: list[dict[str, Any]] = []
    for entry in sorted(os.scandir(models_root), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        name = entry.name
        if "--" not in name or name.startswith("."):
            continue  # not an org--name HF checkpoint dir
        model_dir = Path(entry.path)
        cfg = inspect_model_config(model_dir)
        status, stem = match_audit_status(name, stems)
        domain, caps = classify_model(name, cfg)
        model_entries.append({
            "model_dir": name,
            "org": name.partition("--")[0],
            "name": name.partition("--")[2],
            "path": str(model_dir),
            "audit_status": status,
            "audit_profile_stem": stem,
            "config": cfg,
            "primary_domain": domain,
            "capabilities": caps,
        })

    extra_entries: list[dict[str, Any]] = []
    if extra_root is not None and Path(extra_root).is_dir():
        for entry in sorted(os.scandir(extra_root), key=lambda e: e.name):
            if entry.is_dir() and not entry.name.startswith("."):
                extra_entries.append({"dir": entry.name, "path": entry.path})

    tkg_oracles = inventory_tkg_oracles(kg_dir)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    n_total = len(model_entries)
    n_audited = sum(1 for m in model_entries if m["audit_status"] == "audited")
    domain_counts: dict[str, int] = {d: 0 for d in DOMAINS}
    for m in model_entries:
        domain_counts[m["primary_domain"]] = domain_counts.get(m["primary_domain"], 0) + 1

    bucket_counts = {"bucket1_compile_to_code": 0, "bucket2_hybrid_engine_neural": 0,
                     "bucket3_distill_or_graft": 0}
    all_caps: list[dict[str, Any]] = []
    for m in model_entries:
        for c in m["capabilities"]:
            all_caps.append(c)
            bucket_counts[c["bucket"]] = bucket_counts.get(c["bucket"], 0) + 1

    bucket1_tickets = [c for c in all_caps if c["bucket"] == "bucket1_compile_to_code"]
    # Priority: TKG consumers first (factual lookups are zero-drift wins), then others.
    _prio = {"tkg_oracle": 0, "micode": 1, "cered": 2, "omniworld": 3}
    bucket1_tickets.sort(key=lambda c: (_prio.get(c.get("target_consumer", ""), 9), c["model"]))

    # Resolve compiled-oracle status for every Bucket-1 ticket
    _omniworld_dir = Path(__file__).resolve().parent
    for ticket in bucket1_tickets:
        status, oracle = _resolve_bucket1_status(ticket, _omniworld_dir)
        ticket["status"] = status
        ticket["compiled_oracle"] = oracle

    bucket1_compiled_count = sum(1 for t in bucket1_tickets if t["status"] == "COMPILED")
    bucket1_open_count = sum(1 for t in bucket1_tickets if t["status"] == "OPEN")
    bucket1_closure_pct = round(100.0 * bucket1_compiled_count / max(1, len(bucket1_tickets)), 2)

    atlas = {
        "schema": SCHEMA,
        "generated_at_et": _now_et(),
        "models_root": str(models_root),
        "profiles_dir": str(profiles_dir),
        "kg_dir": str(kg_dir),
        "extra_root": str(extra_root) if extra_root else None,
        "summary": {
            "total_models": n_total,
            "audited_models": n_audited,
            "unaudited_models": n_total - n_audited,
            "domain_breakdown": domain_counts,
            "bucket_counts": bucket_counts,
            "total_capabilities": len(all_caps),
            "bucket1_ticket_count": len(bucket1_tickets),
            "tkg_oracle_count": sum(1 for o in tkg_oracles if o["kind"] == "sqlite_tkg_oracle"),
            "bucket1_compiled_count": bucket1_compiled_count,
            "bucket1_open_count": bucket1_open_count,
            "bucket1_closure_pct": bucket1_closure_pct,
        },
        "models": model_entries,
        "extra_root_datasets": extra_entries,
        "tkg_oracles": tkg_oracles,
        "bucket1_tickets": bucket1_tickets,
        "graft_targets": list(GRAFT_TARGETS),
    }
    return atlas


# ── Markdown rendering ────────────────────────────────────────────────────────
def render_atlas_md(atlas: dict[str, Any]) -> str:
    s = atlas["summary"]
    lines = [
        "# Frontier Capability Atlas",
        "",
        f"_generated {atlas['generated_at_et']}_",
        "",
        f"- models root: `{atlas['models_root']}`",
        f"- profiles dir: `{atlas['profiles_dir']}`",
        f"- KG dir: `{atlas['kg_dir']}`",
        f"- graft targets: {', '.join(atlas['graft_targets'])}",
        "",
        "## Summary",
        "",
        f"- total models: **{s['total_models']}**  audited: **{s['audited_models']}**  "
        f"unaudited: **{s['unaudited_models']}**",
        f"- total capabilities: **{s['total_capabilities']}**  "
        f"Bucket 1 tickets: **{s['bucket1_ticket_count']}**  "
        f"TKG sqlite oracles: **{s['tkg_oracle_count']}**",
        f"- Bucket 1 compiled: **{s.get('bucket1_compiled_count', 0)}**  "
        f"open: **{s.get('bucket1_open_count', 0)}**  "
        f"closure: **{s.get('bucket1_closure_pct', 0.0)}%**",
        "",
        "### Domain breakdown",
        "",
        "| Domain | Models |",
        "|--------|--------|",
    ]
    for dom, cnt in s["domain_breakdown"].items():
        lines.append(f"| {dom} | {cnt} |")
    lines += [
        "",
        "### Bucket breakdown",
        "",
        "| Bucket | Capabilities |",
        "|--------|--------------|",
    ]
    for b, cnt in s["bucket_counts"].items():
        lines.append(f"| {b} | {cnt} |")

    lines += [
        "",
        "## Bucket 1 — Compile-to-Code Deterministic Tickets (priority order)",
        "",
        "| # | Model | Consumer | Ticket | Status |",
        "|---|-------|----------|--------|--------|",
    ]
    for i, c in enumerate(atlas["bucket1_tickets"], 1):
        lines.append(f"| {i} | {c['model']} | {c.get('target_consumer', '?')} | {c.get('actionable_ticket', '?')} | {c.get('status', 'OPEN')} |")

    lines += [
        "",
        "## Bucket 2 — Hybrid Engine + Neural Towers",
        "",
        "| Model | Capability | Engine |",
        "|-------|------------|--------|",
    ]
    for m in atlas["models"]:
        for c in m["capabilities"]:
            if c["bucket"] == "bucket2_hybrid_engine_neural":
                lines.append(f"| {m['model_dir']} | {c['capability']} | {c.get('engine', '?')} |")

    lines += [
        "",
        "## Bucket 3 — Distill / Weight-Graft Teachers",
        "",
        "| Model | Capability | Reuse | Target |",
        "|-------|------------|-------|--------|",
    ]
    for m in atlas["models"]:
        for c in m["capabilities"]:
            if c["bucket"] == "bucket3_distill_or_graft":
                lines.append(
                    f"| {m['model_dir']} | {c['capability']} "
                    f"| {c.get('reuse_strategy', '?')} | {c.get('graft_target', '?')} |")

    lines += [
        "",
        "## Audited vs Unaudited Models",
        "",
        "| Model | Domain | Audit status | Profile stem |",
        "|-------|--------|--------------|--------------|",
    ]
    for m in atlas["models"]:
        lines.append(
            f"| {m['model_dir']} | {m['primary_domain']} | {m['audit_status']} "
            f"| {m['audit_profile_stem'] or '-'} |")

    lines += [
        "",
        "## TKG Oracle Inventory",
        "",
        "| Name | Kind | Tables | Claims | Size bytes |",
        "|------|------|--------|--------|------------|",
    ]
    for o in atlas["tkg_oracles"]:
        lines.append(
            f"| {o['name']} | {o['kind']} | {o.get('table_count', '-')} "
            f"| {o.get('claim_count') if o.get('claim_count') is not None else '-'} "
            f"| {o.get('size_bytes', '-')} |")
    lines.append("")
    return "\n".join(lines)


# ── CLI write path ────────────────────────────────────────────────────────────
def write_atlas(atlas: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    _check_forbidden_write(out_dir / ATLAS_JSON_NAME)
    _check_forbidden_write(out_dir / ATLAS_MD_NAME)
    json_path = out_dir / ATLAS_JSON_NAME
    md_path = out_dir / ATLAS_MD_NAME
    _atomic_write_text(json_path, json.dumps(atlas, indent=2))
    _atomic_write_text(md_path, render_atlas_md(atlas))
    return json_path, md_path


# ── Self-test ─────────────────────────────────────────────────────────────────
def _build_fake_nas(root: Path) -> None:
    """Create a fake NAS tree: 6 representative models + 2 profiles + 1 sqlite oracle."""
    models_root = root / "hf-research"
    profiles = models_root / "profiles"
    kg = root / "cere-intelligence-library" / "knowledge_graph"
    extra = root / "hf-datasets"
    for d in (models_root, profiles, kg, extra):
        d.mkdir(parents=True, exist_ok=True)

    def mk_model(name: str, config: dict | None, extra_files: dict[str, str] | None = None):
        md = models_root / name
        md.mkdir(parents=True, exist_ok=True)
        if config is not None:
            (md / "config.json").write_text(json.dumps(config))
        for fn, content in (extra_files or {}).items():
            (md / fn).write_text(content)

    # 1) Frontier LLM (audited via checkpoint_dir)
    mk_model("Qwen--Qwen4-35B-A3B", {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"hidden_size": 2048, "num_hidden_layers": 48,
                        "num_local_experts": 288, "vocab_size": 256000},
    })
    # 2) UI/Qwen3.5-family GUI teacher (unaudited)
    mk_model("tencent--UI-Mate-27B", {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {"hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 152000},
        "image_token_id": 248056,
        "vision_config": {"hidden_size": 1280, "num_hidden_layers": 32},
    })
    # 3) World/V-JEPA2 frozen tower
    mk_model("facebook--vjepa2-vitl-fpc64-256", {"embed_dim": 1024, "img_size": 256})
    # 4) Audio/EnCodec codec tower
    mk_model("facebook--encodec_24khz", {
        "model_type": "encodec", "architectures": ["Encodec"],
        "hidden_size": 128, "codebook_size": 4096, "audio_channels": 1,
    })
    # 5) Physics/Newton (git checkout — no config.json)
    mk_model("newton-physics--newton", None, extra_files={"README.md": "# newton"})
    # 6) Unaudited frontier LLM
    mk_model("google--gemma-4-31B", {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForCausalLM"],
        "hidden_size": 4608, "num_hidden_layers": 62, "vocab_size": 262144,
    })

    # 2 fake profiles: one audited (matching Qwen dir), one for a non-existent model
    (profiles / "qwen4-35b-a3b.audit.json").write_text(json.dumps({
        "schema": "cere.math.checkpoint_capability_audit/v1",
        "checkpoint_dir": str(models_root / "Qwen--Qwen4-35B-A3B"),
    }))
    (profiles / "phantom-model-x.audit.json").write_text(json.dumps({
        "schema": "cere.math.checkpoint_capability_audit/v1",
        "checkpoint_dir": str(models_root / "phantom-org--Phantom-X"),
    }))
    (profiles / "qwen4-35b-a3b.static_profile.json").write_text(json.dumps({"fake": True}))

    # 1 fake sqlite oracle with knowledge_assets table
    db_path = kg / "coding_invariants.sqlite"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE knowledge_assets (asset_id TEXT, domain TEXT, subject TEXT)")
    con.execute("INSERT INTO knowledge_assets VALUES ('a1', 'coding', 'inv-1')")
    con.commit()
    con.close()
    (kg / "tkg_mounts.json").write_text(json.dumps({"schema": "cere-tkg-v21-mounts/1", "mounts": []}))

    # extra root dataset dir
    (extra / "some--dataset").mkdir(parents=True, exist_ok=True)
    (extra / "some--dataset" / "data.jsonl").write_text("{}\n")


def _run_self_test() -> int:
    print("=== Frontier Capability Atlas self-test ===", flush=True)

    # 1) GPU-1 refusal
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", "gpu-1", "cuda:2"):
        try:
            assert_gpu0_only(bad)
            raise AssertionError(f"assert_gpu0_only accepted forbidden {bad!r}")
        except ValueError:
            pass
    assert_gpu0_only("cuda:0")
    assert_gpu0_only("cpu")
    print("  [PASS] GPU-1 refusal", flush=True)

    # 2) Frozen-baseline write refusal
    for name in FORBIDDEN_WRITE_PATHS:
        try:
            _check_forbidden_write(Path("/tmp/x") / name)
            raise AssertionError(f"forbidden write not blocked: {name}")
        except ValueError:
            pass
    print("  [PASS] frozen-baseline write refusal", flush=True)

    # 3) Fake NAS scan
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _build_fake_nas(root)
        models_root = root / "hf-research"
        profiles = models_root / "profiles"
        kg = root / "cere-intelligence-library" / "knowledge_graph"
        extra = root / "hf-datasets"

        atlas = scan_forest(models_root, profiles, kg, extra_root=extra)

        # audited vs unaudited detection
        by_dir = {m["model_dir"]: m for m in atlas["models"]}
        assert len(by_dir) == 6, f"expected 6 models, got {len(by_dir)}: {sorted(by_dir)}"
        assert by_dir["Qwen--Qwen4-35B-A3B"]["audit_status"] == "audited", "Qwen not detected as audited"
        assert by_dir["Qwen--Qwen4-35B-A3B"]["audit_profile_stem"] == "qwen4-35b-a3b"
        for unaud in ("tencent--UI-Mate-27B", "facebook--vjepa2-vitl-fpc64-256",
                      "facebook--encodec_24khz", "newton-physics--newton",
                      "google--gemma-4-31B"):
            assert by_dir[unaud]["audit_status"] == "unaudited", f"{unaud} should be unaudited"
        assert by_dir["google--gemma-4-31B"]["config"]["num_hidden_layers"] == 62
        assert by_dir["Qwen--Qwen4-35B-A3B"]["config"]["num_local_experts"] == 288
        assert by_dir["newton-physics--newton"]["config"]["config_present"] is False
        print("  [PASS] audited vs unaudited detection (1 audited / 5 unaudited)", flush=True)

        # domains
        assert by_dir["tencent--UI-Mate-27B"]["primary_domain"] == "ui_ux_gui"
        assert by_dir["facebook--encodec_24khz"]["primary_domain"] == "audio_voice_sense"
        assert by_dir["newton-physics--newton"]["primary_domain"] == "world_physics_3d"
        assert by_dir["facebook--vjepa2-vitl-fpc64-256"]["primary_domain"] == "vision_perception"
        assert by_dir["google--gemma-4-31B"]["primary_domain"] == "llm_coding_math"
        print("  [PASS] domain mapping", flush=True)

        # all 3 buckets populated
        s = atlas["summary"]
        for b in ("bucket1_compile_to_code", "bucket2_hybrid_engine_neural", "bucket3_distill_or_graft"):
            assert s["bucket_counts"][b] > 0, f"bucket {b} empty"
        # bucket1 tickets have concrete consumers
        for t in atlas["bucket1_tickets"]:
            assert t.get("target_consumer") in BUCKET1_TARGET_CONSUMERS, f"bad consumer: {t}"
            assert t.get("actionable_ticket"), f"ticket missing: {t}"
            assert t.get("status") in ("COMPILED", "OPEN"), f"bad status: {t}"
            assert isinstance(t.get("compiled_oracle"), str), f"missing compiled_oracle: {t}"
        # bucket1 summary fields present
        assert "bucket1_compiled_count" in s, "missing bucket1_compiled_count"
        assert "bucket1_open_count" in s, "missing bucket1_open_count"
        assert "bucket1_closure_pct" in s, "missing bucket1_closure_pct"
        assert s["bucket1_compiled_count"] + s["bucket1_open_count"] == s["bucket1_ticket_count"]
        # bucket3 reuse strategies are valid
        for m in atlas["models"]:
            for c in m["capabilities"]:
                if c["bucket"] == "bucket3_distill_or_graft":
                    assert c.get("reuse_strategy") in ("direct_weight_graft", "offline_trajectory_distill")
        # UI-Mate is same-family -> direct_weight_graft
        ui_caps = [c for c in by_dir["tencent--UI-Mate-27B"]["capabilities"]
                   if c["bucket"] == "bucket3_distill_or_graft"]
        assert ui_caps and ui_caps[0]["reuse_strategy"] == "direct_weight_graft", \
            f"UI-Mate should be direct_weight_graft: {ui_caps}"
        # Gemma (cross-family) -> offline_trajectory_distill
        g_caps = [c for c in by_dir["google--gemma-4-31B"]["capabilities"]
                  if c["bucket"] == "bucket3_distill_or_graft"]
        assert g_caps and g_caps[0]["reuse_strategy"] == "offline_trajectory_distill"
        # V-JEPA2 is bucket2 frozen tower
        v_caps = by_dir["facebook--vjepa2-vitl-fpc64-256"]["capabilities"]
        assert v_caps and v_caps[0]["bucket"] == "bucket2_hybrid_engine_neural"
        # EnCodec bucket2 + bucket1 codec-boundary oracle
        e_caps = by_dir["facebook--encodec_24khz"]["capabilities"]
        assert any(c["bucket"] == "bucket2_hybrid_engine_neural" for c in e_caps)
        assert any(c["bucket"] == "bucket1_compile_to_code" for c in e_caps)
        print("  [PASS] 3-bucket taxonomy populated with valid strategies", flush=True)

        # TKG oracle inventory
        assert s["tkg_oracle_count"] == 1, f"expected 1 sqlite oracle, got {s['tkg_oracle_count']}"
        oracle = atlas["tkg_oracles"][0]
        assert oracle["claim_count"] == 1, f"oracle claim count wrong: {oracle}"
        assert atlas["extra_root_datasets"], "extra root datasets not inventoried"
        print("  [PASS] TKG oracle + extra-root inventory", flush=True)

        # --write: JSON + MD valid
        out_dir = root / "telemetry"
        jp, mp = write_atlas(atlas, out_dir)
        assert jp.exists() and mp.exists()
        reloaded = json.loads(jp.read_text())
        assert reloaded["schema"] == SCHEMA
        assert reloaded["summary"]["total_models"] == 6
        md = mp.read_text()
        for header in ("# Frontier Capability Atlas", "## Summary", "Bucket 1", "Bucket 2", "Bucket 3",
                       "TKG Oracle Inventory"):
            assert header in md, f"MD missing section: {header}"
        # atomic write: no .tmp left behind
        assert not list(out_dir.glob("*.tmp")), "tmp file left behind"
        print("  [PASS] --write JSON + Markdown valid + atomic", flush=True)

        # frozen-baseline refusal via write_atlas
        try:
            write_atlas(atlas, root / "bad")  # sanity: out_dir arbitrary
        except ValueError:
            pass
        try:
            bad_baseline = sorted(FORBIDDEN_WRITE_PATHS)[0]
            _atomic_write_text(out_dir / bad_baseline, "{}")
            raise AssertionError("forbidden write not blocked at _atomic_write_text")
        except ValueError:
            pass
        print("  [PASS] frozen-baseline refusal at write time", flush=True)

    # 4) Missing models root raises cleanly
    try:
        scan_forest(Path("/nonexistent/xyzzy"), Path("/nonexistent/x"), Path("/nonexistent/y"))
        raise AssertionError("scan_forest accepted missing root")
    except FileNotFoundError:
        pass
    print("  [PASS] missing models root raises FileNotFoundError", flush=True)

    print("=== All self-tests passed ===", flush=True)
    return 0


# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Frontier Capability Atlas: NAS model-estate capability inventory (3-bucket taxonomy)")
    parser.add_argument("--self-test", action="store_true", help="Run hermetic self-test")
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--profiles-dir", type=Path, default=None,
                        help="Audited-profile dir (default: <models-root>/profiles)")
    parser.add_argument("--kg-dir", type=Path, default=DEFAULT_KG_DIR)
    parser.add_argument("--extra-root", type=Path, default=None,
                        help="Optional extra dataset root (e.g. /mnt/nas/Models/hf-datasets)")
    parser.add_argument("--device", default="cpu",
                        help="Declared device (CPU-only tool; GPU-1 refs are refused)")
    parser.add_argument("--write", action="store_true", help="Write atlas JSON+MD")
    parser.add_argument("--out-dir", type=Path, default=Path("/var/lib/axon-forge/telemetry"))
    parser.add_argument("--json", action="store_true", help="Print full JSON atlas to stdout")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test()

    assert_gpu0_only(args.device)
    profiles_dir = args.profiles_dir if args.profiles_dir else args.models_root / "profiles"

    atlas = scan_forest(args.models_root, profiles_dir, args.kg_dir, extra_root=args.extra_root)
    s = atlas["summary"]
    print(f"models: {s['total_models']} (audited {s['audited_models']}, unaudited {s['unaudited_models']})")
    print(f"capabilities: {s['total_capabilities']} | buckets: {s['bucket_counts']}")
    print(f"bucket1 tickets: {s['bucket1_ticket_count']} | tkg oracles: {s['tkg_oracle_count']}")

    if args.json:
        print(json.dumps(atlas, indent=2))
    if args.write:
        jp, mp = write_atlas(atlas, args.out_dir)
        print(f"wrote {jp}")
        print(f"wrote {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())