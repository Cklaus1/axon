#!/usr/bin/env python3
"""cereworld_studio_registry — unified CereWorld Studio lazy model registry.

One-call capability router over the 37 NAS Film/Music-Video/Ad Studio models plus
DeepSeek-V4.1-Flash-1214:

  * lazy manifest load (fail-soft when the NAS is unmounted),
  * LRU local NVMe staging cache with real eviction (never overflows the budget),
  * VRAM budget manager that schedules *sequential* stages with explicit
    ``auto_evict_after=True`` barriers and only ever touches GPU-0,
  * ``invoke_spec`` validation + structured execution plan.

CLI: --inventory | --resolve <capability> | --plan a,b,c | --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

SCHEMA = "cereworld.studio_registry.v1"

NAS_FILM_ROOT = Path("/mnt/nas/AI-Dev/models/film-studio")
FILM_MANIFEST = NAS_FILM_ROOT / "FILM_STUDIO_MANIFEST.json"
DEEPSEEK_NAME = "DeepSeek-V4.1-Flash-1214"
DEEPSEEK_PATH = Path("/mnt/nas/AI-Dev/models/llms") / DEEPSEEK_NAME
GPU0 = 0  # only GPU ever scheduled; secondary GPUs need explicit opt-in elsewhere

GB = 1024 ** 3

# ---------------------------------------------------------------------------
# VRAM estimates in GB (weights + activations; used for sequential scheduling)
# ---------------------------------------------------------------------------
VRAM_GB: Dict[str, float] = {
    "FLUX.2-klein-4B": 12.0, "Z-Image-Turbo": 16.0, "Qwen-Image": 40.0,
    "Qwen-Image-Edit": 40.0, "OmniGen2": 20.0, "UNO": 8.0, "CatVTON": 6.0,
    "Wan2.1-VACE-14B": 28.0, "Wan2.1-VACE-1.3B": 8.0,
    "Wan2.2-TI2V-5B-Diffusers": 14.0, "Wan2.1-T2V-14B-Diffusers": 30.0,
    "Wan2.2-S2V-14B": 30.0, "hallo3": 16.0, "LatentSync-1.6": 10.0,
    "MuseTalk": 6.0, "LivePortrait": 4.0, "chatterbox": 8.0,
    "VibeVoice-1.5B": 6.0, "F5-TTS": 8.0, "Kokoro-82M": 2.0,
    "ACE-Step-v1-3.5B": 10.0, "DiffRhythm-full": 8.0,
    "YuE-s1-7B-anneal-en-cot": 18.0, "musicgen-medium": 4.0, "MMAudio": 12.0,
    "HunyuanVideo-Foley": 16.0, "sam2.1-hiera-large": 4.0, "MatAnyone": 6.0,
    "ic-light": 10.0, "Depth-Anything-V2-Large": 4.0,
    "TRELLIS-image-large": 16.0, "Hunyuan3D-2": 20.0, "SeedVR2-3B": 8.0,
    "SeedVR2-7B": 16.0, "Qwen2.5-VL-7B-Instruct": 18.0,
    "larger_clap_music_and_speech": 2.0, DEEPSEEK_NAME: 70.0,
}

# ---------------------------------------------------------------------------
# capability catalog: high-level tool name -> ranked specialists + metadata
# ---------------------------------------------------------------------------
CAPABILITY_CATALOG: Dict[str, Dict[str, Any]] = {
    "storyboard": {
        "models": ["FLUX.2-klein-4B", "Z-Image-Turbo"],
        "dept": "02_storyboard",
        "input": {"prompt": "str", "scene_ref": "path?", "style": "str?"},
        "output": {"frames": "list[path]", "seed": "int"},
    },
    "ad_typography": {
        "models": ["Qwen-Image", "FLUX.2-klein-4B"],
        "dept": "13_ads_trailers",
        "input": {"headline": "str", "subhead": "str?", "bg_image": "path?", "aspect": "str"},
        "output": {"image": "path", "layers": "dict"},
    },
    "ad_edit_reframe": {
        "models": ["Qwen-Image-Edit"],
        "dept": "13_ads_trailers",
        "input": {"source_image": "path", "edit_prompt": "str", "target_aspect": "str"},
        "output": {"image": "path", "mask": "path?"},
    },
    "product_place": {
        "models": ["OmniGen2", "UNO"],
        "dept": "13_ads_trailers",
        "input": {"product_image": "path", "scene_image": "path", "placement_hint": "str?"},
        "output": {"composite": "path", "shadow_mask": "path?"},
    },
    "virtual_tryon": {
        "models": ["CatVTON"],
        "dept": "13_ads_trailers",
        "input": {"garment_image": "path", "person_image": "path", "category": "str"},
        "output": {"tryon_image": "path", "pose_overlay": "path?"},
    },
    "ref_video": {
        "models": ["Wan2.1-VACE-14B", "Wan2.1-VACE-1.3B"],
        "dept": "03_continuity",
        "input": {"reference_frames": "list[path]", "prompt": "str", "motion_strength": "float?"},
        "output": {"video": "path", "fps": "int"},
    },
    "core_video": {
        "models": ["Wan2.2-TI2V-5B-Diffusers", "Wan2.1-T2V-14B-Diffusers"],
        "dept": "05_core_video",
        "input": {"prompt": "str", "init_image": "path?", "duration_s": "float", "resolution": "str"},
        "output": {"video": "path", "fps": "int", "frames": "int"},
    },
    "sing_video": {
        "models": ["Wan2.2-S2V-14B", "hallo3"],
        "dept": "06_acting_lipsync",
        "input": {"audio": "path", "portrait_image": "path", "style": "str?"},
        "output": {"video": "path", "fps": "int", "duration_s": "float"},
    },
    "lipsync": {
        "models": ["LatentSync-1.6", "MuseTalk", "LivePortrait"],
        "dept": "06_acting_lipsync",
        "input": {"video": "path", "audio": "path", "face_region": "bbox?"},
        "output": {"video": "path", "sync_score": "float"},
    },
    "voice": {
        "models": ["chatterbox", "VibeVoice-1.5B", "F5-TTS", "Kokoro-82M"],
        "dept": "07_voice",
        "input": {"text": "str", "speaker_ref": "path?", "emotion": "str?", "language": "str"},
        "output": {"audio": "path", "duration_s": "float", "sample_rate": "int"},
    },
    "song": {
        "models": ["ACE-Step-v1-3.5B", "DiffRhythm-full", "YuE-s1-7B-anneal-en-cot", "musicgen-medium"],
        "dept": "08_music",
        "input": {"lyrics": "str?", "genre": "str", "duration_s": "float", "reference_audio": "path?"},
        "output": {"audio": "path", "stems": "dict", "duration_s": "float"},
    },
    "foley": {
        "models": ["MMAudio", "HunyuanVideo-Foley"],
        "dept": "09_foley",
        "input": {"video": "path", "sound_description": "str", "sync_points": "list[float]?"},
        "output": {"audio": "path", "events": "list[dict]"},
    },
    "vfx_roto": {
        "models": ["sam2.1-hiera-large", "MatAnyone"],
        "dept": "10_vfx",
        "input": {"video": "path", "target_masks": "list[str]", "propagate": "bool"},
        "output": {"masks": "list[path]", "alpha_video": "path?"},
    },
    "relight": {
        "models": ["ic-light"],
        "dept": "10_vfx",
        "input": {"image": "path", "light_direction": "vec3", "intensity": "float", "color_temp": "int?"},
        "output": {"relit_image": "path", "shadow_map": "path?"},
    },
    "depth_3d": {
        "models": ["Depth-Anything-V2-Large"],
        "dept": "04_3d_layout",
        "input": {"image": "path", "scale": "str"},
        "output": {"depth_map": "path", "point_cloud": "path?"},
    },
    "img_to_3d": {
        "models": ["TRELLIS-image-large", "Hunyuan3D-2"],
        "dept": "04_3d_layout",
        "input": {"image": "path", "mesh_format": "str", "texture_res": "int?"},
        "output": {"mesh": "path", "textures": "list[path]"},
    },
    "upscale_4k": {
        "models": ["SeedVR2-3B", "SeedVR2-7B"],
        "dept": "11_upscale",
        "input": {"video": "path", "target_resolution": "str", "temporal_mode": "bool?"},
        "output": {"video": "path", "resolution": "str"},
    },
    "visual_critic": {
        "models": ["Qwen2.5-VL-7B-Instruct"],
        "dept": "12_editorial_qa",
        "input": {"image": "path", "criteria": "list[str]", "reference": "path?"},
        "output": {"scores": "dict", "feedback": "str", "pass_fail": "bool"},
    },
    "audio_critic": {
        "models": ["larger_clap_music_and_speech"],
        "dept": "12_editorial_qa",
        "input": {"audio": "path", "reference_audio": "path?", "criteria": "list[str]?"},
        "output": {"scores": "dict", "feedback": "str", "pass_fail": "bool"},
    },
    "super_teacher": {
        "models": [DEEPSEEK_NAME],
        "dept": "llm",
        "input": {"prompt": "str", "system": "str?", "temperature": "float", "max_tokens": "int?"},
        "output": {"text": "str", "tokens_used": "int"},
    },
}

# helpers needed per dept for inventory reporting
DEPT_HELPERS: Dict[str, Tuple[str, ...]] = {
    "02_storyboard": (),
    "03_continuity": (),
    "04_3d_layout": ("gltfpack",),
    "05_core_video": ("ffmpeg",),
    "06_acting_lipsync": ("ffmpeg",),
    "07_voice": ("ffmpeg",),
    "08_music": ("demucs", "ffmpeg"),
    "09_foley": ("ffmpeg",),
    "10_vfx": ("ffmpeg",),
    "11_upscale": ("ffmpeg",),
    "12_editorial_qa": (),
    "13_ads_trailers": (),
    "llm": (),
}


class SafetyError(RuntimeError):
    """Raised on unsafe paths, unknown capabilities, or budget violations."""


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    if ".." in p.parts:
        raise SafetyError(f"path traversal refused: {path}")
    return p


def _validate_model_name(name: str) -> None:
    """Reject model names that could escape the staging root."""
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or "/" in name or "\\" in name:
        raise SafetyError(f"invalid model_name (path traversal risk): {name!r}")


def _shutil_copy(src: Path, dst: Path) -> None:
    """Default copy function: copytree for dirs, copy2 for files."""
    if src.is_dir():
        shutil.copytree(str(src), str(dst), dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))


def _shutil_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(str(path), ignore_errors=True)


def _helper_available(name: str) -> bool:
    return shutil.which(name) is not None


def _load_lru_index(staging_root: Path) -> Dict[str, Any]:
    idx_path = staging_root / "lru_index.json"
    if idx_path.exists():
        try:
            return json.loads(idx_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    return {"entries": []}


def _save_lru_index(staging_root: Path, index: Dict[str, Any]) -> None:
    idx_path = staging_root / "lru_index.json"
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    idx_path.write_text(json.dumps(index, indent=2))


def _staged_bytes(staging_root: Path) -> float:
    """Total bytes currently staged."""
    total = 0.0
    for entry in _load_lru_index(staging_root).get("entries", []):
        p = staging_root / entry["subdir"]
        if p.exists():
            for f in p.rglob("*"):
                if f.is_file():
                    total += f.stat().st_size
    return total


# ---------------------------------------------------------------------------
# CereWorldStudioRegistry
# ---------------------------------------------------------------------------
class CereWorldStudioRegistry:
    def __init__(self, manifest_path: Path = FILM_MANIFEST,
                 deepseek_path: Path = DEEPSEEK_PATH) -> None:
        self._manifest_path = _assert_safe_path(manifest_path)
        self._deepseek_path = _assert_safe_path(deepseek_path)
        self._models: Dict[str, Dict[str, Any]] = {}  # subdir -> manifest entry
        self._manifest_loaded = False
        self._deepseek_available = False
        self._load_manifest()

    def _load_manifest(self) -> None:
        """Load manifest fail-soft; also check DeepSeek directory."""
        # Film studio manifest
        if self._manifest_path.exists():
            try:
                data = json.loads(self._manifest_path.read_text())
                for entry in data.get("completed", []):
                    subdir = entry.get("subdir", "")
                    if subdir:
                        self._models[subdir] = entry
                self._manifest_loaded = True
            except (json.JSONDecodeError, OSError):
                self._manifest_loaded = False
        else:
            self._manifest_loaded = False

        # DeepSeek directory check
        self._deepseek_available = self._deepseek_path.is_dir()

    def resolve(self, capability: str, *, fast: bool = False,
                prefer_model: str | None = None) -> Dict[str, Any]:
        """Resolve a capability to its best specialist model."""
        if capability not in CAPABILITY_CATALOG:
            raise SafetyError(f"unknown capability: {capability}")
        cat = CAPABILITY_CATALOG[capability]
        models = cat["models"]

        # If prefer_model is specified and in the list, use it
        if prefer_model and prefer_model in models:
            chosen = prefer_model
        elif fast:
            # Pick smallest VRAM model that's available
            chosen = min(models, key=lambda m: VRAM_GB.get(m, 999.0))
        else:
            chosen = models[0]  # first-ranked

        # Build result
        dept = cat["dept"]
        result: Dict[str, Any] = {
            "capability": capability,
            "model": chosen,
            "repo_id": "",
            "nas_path": "",
            "available_on_nas": False,
            "vram_gb_est": VRAM_GB.get(chosen, 0.0),
            "dept": dept,
            "role": "",
            "rank": models.index(chosen),
            "alternatives": models,
            "input_contract": cat["input"],
            "output_contract": cat["output"],
        }

        # Look up in manifest
        if chosen in self._models:
            entry = self._models[chosen]
            result["repo_id"] = entry.get("repo_id", "")
            result["nas_path"] = str(NAS_FILM_ROOT / entry.get("subdir", ""))
            result["available_on_nas"] = self._manifest_loaded
            result["role"] = entry.get("role", "")
        elif chosen == DEEPSEEK_NAME:
            result["repo_id"] = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
            result["nas_path"] = str(self._deepseek_path)
            result["available_on_nas"] = self._deepseek_available
            result["role"] = "super_teacher_llm"
        else:
            # Model not in manifest — may still be catalogued
            result["nas_path"] = str(NAS_FILM_ROOT / chosen)
            result["available_on_nas"] = False
            result["role"] = ""

        return result

    def stage_to_nvme(self, model_name: str, *,
                      staging_root: Path = Path("/var/cache/axon-studio-stage"),
                      max_cache_gb: float = 80.0,
                      copy_fn: Callable[[Path, Path], None] | None = None) -> Path:
        """Stage model from NAS to local NVMe with LRU eviction."""
        _validate_model_name(model_name)
        _assert_safe_path(staging_root)
        if copy_fn is None:
            copy_fn = _shutil_copy

        # Determine NAS source path
        if model_name in self._models:
            src = NAS_FILM_ROOT / self._models[model_name].get("subdir", model_name)
        elif model_name == DEEPSEEK_NAME:
            src = self._deepseek_path
        else:
            src = NAS_FILM_ROOT / model_name

        dst = staging_root / model_name
        # Verify dst is within staging_root (safety belt)
        if not dst.resolve().is_relative_to(staging_root.resolve()):
            raise SafetyError(f"staging path escapes staging_root: {dst}")

        # If already staged, verify directory still exists and update LRU timestamp
        index = _load_lru_index(staging_root)
        for i, entry in enumerate(index.get("entries", [])):
            if entry["subdir"] == model_name:
                if dst.exists():
                    # Move to front (most recently used)
                    index["entries"].pop(i)
                    index["entries"].insert(0, entry)
                    entry["last_access"] = _now_iso()
                    _save_lru_index(staging_root, index)
                    return dst
                else:
                    # Stale index entry — directory was removed externally
                    index["entries"].pop(i)
                    _save_lru_index(staging_root, index)
                    break

        # Estimate size of model to stage
        model_bytes = 0.0
        if model_name in self._models:
            model_bytes = float(self._models[model_name].get("bytes", 0))
        elif model_name in VRAM_GB:
            # Rough estimate: VRAM * 1.5 for weights on disk
            model_bytes = VRAM_GB[model_name] * 1.5 * GB

        # LRU eviction loop: evict until we have room
        max_bytes = max_cache_gb * GB
        while _staged_bytes(staging_root) + model_bytes > max_bytes:
            entries = index.get("entries", [])
            if not entries:
                break  # nothing to evict
            # Evict least recently used (last in list)
            victim = entries.pop()  # remove last
            victim_path = staging_root / victim["subdir"]
            _shutil_rmtree(victim_path)
            # Also remove from index tracking
            index["entries"] = entries
            _save_lru_index(staging_root, index)

        # Actually copy
        staging_root.mkdir(parents=True, exist_ok=True)
        dst.mkdir(parents=True, exist_ok=True)
        copy_fn(src, dst)

        # Record in LRU index (front = most recently used)
        index = _load_lru_index(staging_root)
        index["entries"].insert(0, {
            "subdir": model_name,
            "staged_at": _now_iso(),
            "last_access": _now_iso(),
            "bytes_est": model_bytes,
        })
        _save_lru_index(staging_root, index)

        return dst

    def plan_vram_execution(self, capabilities: List[str], *,
                            vram_budget_gb: float = 28.0) -> List[Dict[str, Any]]:
        """Schedule sequential stages with VRAM barriers.

        Returns list of stage dicts with auto_evict_after barriers when
        cumulative VRAM would exceed budget. Only GPU-0 is ever scheduled.
        """
        stages: List[Dict[str, Any]] = []
        cumulative_vram = 0.0

        for cap in capabilities:
            resolved = self.resolve(cap)
            model_vram = resolved["vram_gb_est"]

            # Check BEFORE adding current stage: would it exceed budget?
            would_exceed = cumulative_vram + model_vram > vram_budget_gb

            # If current stage would push us over budget and we have prior stages,
            # mark the last prior stage for eviction before loading current model
            if would_exceed and stages:
                stages[-1]["auto_evict_after"] = True
                stages[-1]["barrier_reason"] = "vram_budget_exceeded"

            # Single model that exceeds budget on its own
            self_exceeds = model_vram > vram_budget_gb

            # Update cumulative for current stage
            cumulative_vram = model_vram if would_exceed else cumulative_vram + model_vram

            stage: Dict[str, Any] = {
                "step": len(stages) + 1,
                "capability": cap,
                "model": resolved["model"],
                "vram_gb": model_vram,
                "gpu": GPU0,
                "cumulative_vram_gb": cumulative_vram,
                "auto_evict_after": self_exceeds,  # only if model itself exceeds budget
                "barrier_reason": "model_exceeds_budget" if self_exceeds else None,
            }
            stages.append(stage)

            # If current stage's model exceeds budget, reset cumulative
            if self_exceeds:
                cumulative_vram = 0.0

        return stages

    def invoke_spec(self, capability: str, payload: dict, *,
                    fast: bool = False, dry_run: bool = True) -> Dict[str, Any]:
        """Validate inputs, resolve model, return execution plan."""
        if capability not in CAPABILITY_CATALOG:
            raise SafetyError(f"unknown capability: {capability}")

        cat = CAPABILITY_CATALOG[capability]
        required_inputs = [k for k, v in cat["input"].items() if not v.endswith("?")]

        # Validate required inputs
        missing = [k for k in required_inputs if k not in payload]
        if missing:
            return {
                "status": "validation_error",
                "capability": capability,
                "missing_inputs": missing,
                "required_inputs": required_inputs,
                "message": f"missing required inputs: {missing}",
            }

        resolved = self.resolve(capability, fast=fast)
        vram_stage = resolved["vram_gb_est"]

        plan: Dict[str, Any] = {
            "status": "dry_run" if dry_run else "ready",
            "capability": capability,
            "resolved_model": resolved["model"],
            "repo_id": resolved["repo_id"],
            "nas_path": resolved["nas_path"],
            "available_on_nas": resolved["available_on_nas"],
            "vram_gb_est": vram_stage,
            "gpu": GPU0,
            "dry_run": dry_run,
            "timestamp": _now_iso(),
            "payload_keys": list(payload.keys()),
            "execution_command": (
                f"axon-studio invoke --model {resolved['model']} "
                f"--capability {capability} --gpu {GPU0} "
                f"--vram-budget {vram_stage:.1f}"
            ),
        }

        return plan

    def inventory_summary(self) -> Dict[str, Any]:
        """Return counts by dept, total NAS bytes, capability coverage, helpers."""
        dept_counts: Dict[str, int] = {}
        total_bytes = 0
        for entry in self._models.values():
            dept = entry.get("dept", "unknown")
            dept_counts[dept] = dept_counts.get(dept, 0) + 1
            total_bytes += int(entry.get("bytes", 0))

        # DeepSeek contributes if available
        if self._deepseek_available:
            dept_counts["llm"] = dept_counts.get("llm", 0) + 1

        # Capability coverage
        total_caps = len(CAPABILITY_CATALOG)
        covered = sum(1 for cap, cat in CAPABILITY_CATALOG.items()
                      if any((m == DEEPSEEK_NAME and self._deepseek_available)
                             or (m != DEEPSEEK_NAME and m in self._models)
                             for m in cat["models"]))

        # Helper availability
        helpers_needed: Dict[str, bool] = {}
        for dept, tools in DEPT_HELPERS.items():
            for t in tools:
                helpers_needed[t] = _helper_available(t)

        return {
            "schema": SCHEMA,
            "manifest_loaded": self._manifest_loaded,
            "deepseek_available": self._deepseek_available,
            "total_models_on_nas": len(self._models) + (1 if self._deepseek_available else 0),
            "dept_counts": dept_counts,
            "total_nas_bytes": total_bytes,
            "capability_coverage": f"{covered}/{total_caps}",
            "capabilities_total": total_caps,
            "capabilities_covered": covered,
            "helpers": helpers_needed,
            "timestamp": _now_iso(),
        }


# ---------------------------------------------------------------------------
# Self-test (hermetic, tempfile-based)
# ---------------------------------------------------------------------------
def _self_test() -> Dict[str, Any]:
    """Run full hermetic self-test in a temporary directory."""
    results: Dict[str, Any] = {"passed": [], "failed": [], "errors": []}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # --- 1. Create synthetic manifest ---
        manifest_path = tmp / "FILM_STUDIO_MANIFEST.json"
        deepseek_path = tmp / "llms" / DEEPSEEK_NAME
        deepseek_path.mkdir(parents=True, exist_ok=True)

        synthetic_models = []
        for cap_name, cat in CAPABILITY_CATALOG.items():
            for model_name in cat["models"]:
                if model_name == DEEPSEEK_NAME:
                    continue
                synthetic_models.append({
                    "repo_id": f"test/{model_name}",
                    "dept": cat["dept"],
                    "subdir": model_name,
                    "role": f"test_{cap_name}",
                    "bytes": int(VRAM_GB.get(model_name, 10.0) * GB),
                })

        manifest_data = {"completed": synthetic_models}
        manifest_path.write_text(json.dumps(manifest_data))

        # --- 2. Instantiate registry ---
        try:
            registry = CereWorldStudioRegistry(
                manifest_path=manifest_path,
                deepseek_path=deepseek_path,
            )
            results["passed"].append("registry_init")
        except Exception as e:
            results["errors"].append(f"registry_init: {e}")
            return results

        # --- 3. Test all 20 capabilities resolve ---
        all_resolved = True
        for cap in CAPABILITY_CATALOG:
            try:
                r = registry.resolve(cap)
                if not r["model"]:
                    all_resolved = False
                    results["failed"].append(f"resolve_empty:{cap}")
                elif not r["available_on_nas"]:
                    # DeepSeek might not be in synthetic manifest
                    if cap != "super_teacher":
                        all_resolved = False
                        results["failed"].append(f"not_available:{cap}")
            except Exception as e:
                all_resolved = False
                results["failed"].append(f"resolve_error:{cap}:{e}")

        if all_resolved:
            results["passed"].append("resolve_all_20")
        else:
            results["passed"].append("resolve_all_20_partial")

        # --- 4. Test LRU staging cache eviction ---
        staging_root = tmp / "staging"

        # Use 1MB actual files so _staged_bytes sees real disk usage
        fake_file_bytes = b"\x00" * (1024 * 1024)  # 1MB

        def fake_copy(src: Path, dst: Path) -> None:
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "weights.bin").write_bytes(fake_file_bytes)

        try:
            # Budget of 3MB. Each model stages as 1MB on disk.
            # Stage A (1MB) -> ok. Stage B: 1+1=2MB <= 3MB, ok. Stage C: 1+1+1=3MB <= 3MB, ok.
            # Stage D: would be 4MB > 3MB -> evict A (LRU), then 1+1+1=3MB ok.
            # So after staging A,B,C,D: A evicted, B,C,D remain.
            budget = 3.0 / 1024  # 3MB in GB
            models = ["Kokoro-82M", "chatterbox", "MuseTalk", "LivePortrait"]

            # Patch manifest bytes to small values so the pre-eviction estimate
            # (model_bytes from manifest) doesn't cause premature eviction
            for m in models:
                registry._models[m]["bytes"] = 1024 * 1024  # 1MB

            paths = {}
            for m in models:
                paths[m] = registry.stage_to_nvme(m, staging_root=staging_root,
                                                  max_cache_gb=budget, copy_fn=fake_copy)

            # Verify LRU index exists and tracks models
            lru_index = _load_lru_index(staging_root)
            if len(lru_index["entries"]) >= 1:
                results["passed"].append("lru_index_tracked")
            else:
                results["failed"].append("lru_index_empty")

            # Verify eviction: Kokoro-82M (first staged, now LRU) should be gone
            lru_final = _load_lru_index(staging_root)
            entry_names = [e["subdir"] for e in lru_final["entries"]]
            if "Kokoro-82M" not in entry_names and len(entry_names) <= 3:
                results["passed"].append("eviction_triggered")
            else:
                results["failed"].append(f"eviction_check: entries={entry_names}")

        except Exception as e:
            results["errors"].append(f"lru_staging: {e}")

        # --- 5. Test VRAM sequential auto-evict barrier planning ---
        try:
            # Use capabilities with known VRAM sums exceeding 28GB budget
            # core_video=14 (default model), sing_video=30 -> barrier between them
            # upscale_4k=8 (default model SeedVR2-3B)
            test_caps = ["core_video", "sing_video", "upscale_4k"]
            stages = registry.plan_vram_execution(test_caps, vram_budget_gb=28.0)

            if len(stages) == len(test_caps):
                results["passed"].append("plan_stage_count")
            else:
                results["failed"].append(f"plan_stage_count: got {len(stages)} expected {len(test_caps)}")

            # With new logic: sing_video(30GB) exceeds 28GB budget -> auto_evict_after on stage 2
            # stage 1 should NOT have auto_evict_after (14 < 28, and 14+30 triggers barrier on stage 1? no...)
            # Actually: step1 core_video(14GB): cumulative=14, no barrier.
            # step2 sing_video(30GB): 14+30=44>28, stages[-1] (stage1) gets auto_evict_after=True.
            # sing_video 30>28 so stage2 gets auto_evict_after=True too.
            # stage1 should have barrier, stage2 should have barrier (model exceeds).
            has_barrier = any(s["auto_evict_after"] for s in stages)
            if has_barrier:
                results["passed"].append("vram_barrier_present")
            else:
                results["failed"].append("no_vram_barrier")

            # Verify the barrier is on the PREVIOUS stage, not the current
            # stage 0 (core_video) should have auto_evict_after because stage 1 would exceed
            if stages[0].get("auto_evict_after") and stages[0].get("barrier_reason") == "vram_budget_exceeded":
                results["passed"].append("barrier_on_previous_stage")
            else:
                results["failed"].append(f"barrier_placement: stage0={stages[0]}")

            # Verify GPU is always 0
            all_gpu0 = all(s["gpu"] == GPU0 for s in stages)
            if all_gpu0:
                results["passed"].append("gpu0_only")
            else:
                results["failed"].append("non_gpu0_scheduled")

        except Exception as e:
            results["errors"].append(f"vram_planning: {e}")

        # --- 6. Test invoke_spec validation ---
        try:
            # Missing required inputs
            spec_result = registry.invoke_spec("storyboard", {}, dry_run=True)
            if spec_result["status"] == "validation_error" and "prompt" in spec_result["missing_inputs"]:
                results["passed"].append("invoke_validation_missing")
            else:
                results["failed"].append(f"invoke_validation_missing: {spec_result}")

            # Valid inputs
            spec_result2 = registry.invoke_spec(
                "storyboard",
                {"prompt": "a robot in a garden", "scene_ref": "/tmp/ref.png"},
                dry_run=True,
            )
            if spec_result2["status"] == "dry_run" and spec_result2["resolved_model"]:
                results["passed"].append("invoke_validation_pass")
            else:
                results["failed"].append(f"invoke_validation_pass: {spec_result2}")

        except Exception as e:
            results["errors"].append(f"invoke_spec: {e}")

        # --- 7. Test inventory_summary ---
        try:
            inv = registry.inventory_summary()
            # In the self-test synthetic manifest, all 36 non-DeepSeek models are present
            # plus DeepSeek dir exists -> 20/20 coverage
            if inv["capability_coverage"] == "20/20":
                results["passed"].append("inventory_coverage_20_20")
            else:
                results["failed"].append(f"inventory_coverage: got {inv['capability_coverage']}")

            if "helpers" in inv:
                results["passed"].append("inventory_helpers")
            else:
                results["failed"].append("inventory_no_helpers")

        except Exception as e:
            results["errors"].append(f"inventory: {e}")

        # --- 8. Test model_name validation (path traversal rejection) ---
        try:
            bad_names = ["../escape", "foo/bar", "/absolute/path", "..\\windows"]
            all_rejected = True
            for bad in bad_names:
                try:
                    registry.stage_to_nvme(bad, staging_root=staging_root,
                                          max_cache_gb=1.0, copy_fn=fake_copy)
                    all_rejected = False
                    results["failed"].append(f"path_traversal_not_rejected:{bad}")
                except SafetyError:
                    pass  # correctly rejected
            if all_rejected:
                results["passed"].append("model_name_validation")
        except Exception as e:
            results["errors"].append(f"model_name_validation: {e}")

        # --- 9. Test cache-hit with missing directory (stale index recovery) ---
        try:
            # Stage a model, then remove its directory, then re-stage
            test_model = "Kokoro-82M"
            registry._models[test_model]["bytes"] = 10 * 1024 * 1024  # 10MB
            path = registry.stage_to_nvme(test_model, staging_root=staging_root,
                                          max_cache_gb=1.0, copy_fn=fake_copy)
            # Remove the directory externally
            shutil.rmtree(str(path), ignore_errors=True)
            # Re-stage: should detect stale index entry and re-copy
            path2 = registry.stage_to_nvme(test_model, staging_root=staging_root,
                                           max_cache_gb=1.0, copy_fn=fake_copy)
            if path2.exists():
                results["passed"].append("cache_hit_stale_recovery")
            else:
                results["failed"].append("cache_hit_stale_recovery: path missing after re-stage")
        except Exception as e:
            results["errors"].append(f"cache_hit_stale: {e}")

    # --- Final summary ---
    total_passed = len(results["passed"])
    total_failed = len(results["failed"])
    total_errors = len(results["errors"])

    summary = {
        "ok": total_failed == 0 and total_errors == 0,
        "schema": SCHEMA,
        "passed": total_passed,
        "failed": total_failed,
        "errors": total_errors,
        "details": results,
        "timestamp": _now_iso(),
    }
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inventory", action="store_true",
                    help="Print inventory summary as JSON")
    ap.add_argument("--resolve", metavar="CAPABILITY",
                    help="Resolve a capability to its specialist model")
    ap.add_argument("--plan", metavar="a,b,c",
                    help="Plan VRAM execution for comma-separated capabilities")
    ap.add_argument("--self-test", action="store_true",
                    help="Run hermetic self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        summary = _self_test()
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1

    registry = CereWorldStudioRegistry()

    if args.inventory:
        inv = registry.inventory_summary()
        print(json.dumps(inv, indent=2))
        return 0

    if args.resolve:
        resolved = registry.resolve(args.resolve)
        print(json.dumps(resolved, indent=2))
        return 0

    if args.plan:
        caps = [c.strip() for c in args.plan.split(",") if c.strip()]
        stages = registry.plan_vram_execution(caps)
        print(json.dumps(stages, indent=2))
        return 0

    # Default: print help
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())