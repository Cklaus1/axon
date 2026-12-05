#!/usr/bin/env python3
"""Fourth-Wave Frontier Harvester for CERE Intelligence (Signals #1–#4).

Harvests four frontier engineering signals from live NAS model profiles and
the compiled ``cere-math physics`` engine without mutating NAS or runtime state:

1. **Signal #1 — Multimodal Vision/Audio -> Code Grounding**
   (``MultimodalCodeGroundingHarvester``): Inventories ``vision_encoder`` and
   ``audio_encoder`` towers across ``*.audit.json`` and ``*.static_profile.json``,
   defines verifiable multimodal coding task schemas, and enforces fail-closed
   cross-modal projector alignment invariants.
2. **Signal #2 — Multi-Agent Delegation & Conflict-Resolution Protocols**
   (``MultiAgentProtocolHarvester``): Formally verifies multi-worker sharding
   plans for strict pairwise write-set disjointness, Kahn's-algorithm DAG
   acyclicity, worktree isolation compliance, and deterministic atomic merge
   ordering, emitting verified ``micode``/swarm templates and a conflict-recovery
   state machine.
3. **Signal #3 — Empirical Initialization & Depth-Scaling Laws**
   (``EmpiricalInitScalingMiner``): Mines all live ``*.static_profile.json``
   profiles to fit layer-depth vs. L2-norm growth slopes
   ``d(log_norm)/d(depth_frac)``, stable-rank depth trajectories, 6-sigma
   outlier bounds, and MoE router scale/redundancy priors consumable by
   ``cere-math synthesize``.
4. **Signal #4 — Hardware-Algorithm Kernel Co-Design Profiler**
   (``HardwareKernelCodesignProfiler``): Executes live ``cere-math physics``
   across shipped descriptors (``inkling-2-mini.json``,
   ``qwen38-flash-next.json``, ``dice-8b.json``) and hardware targets
   (``blackwell_sm120``, ``rtx5090``, ``rdna3_evo``), pairing 2026 NAS
   architectural motifs with roofline bottlenecks, L2 loop-core residency,
   CUDA Graph safety, and ``effective_intelligence_per_sec`` Pareto rankings.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import heapq
import json
import math
import os
import posixpath
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_MULTIMODAL_GROUNDING = "cere.fourth_wave.multimodal_code_grounding/v1"
SCHEMA_MULTI_AGENT_PROTOCOLS = "cere.fourth_wave.multi_agent_protocols/v1"
SCHEMA_EMPIRICAL_INIT_SCALING = "cere.fourth_wave.empirical_init_scaling_laws/v1"
SCHEMA_HARDWARE_KERNEL_CODESIGN = "cere.fourth_wave.hardware_kernel_codesign/v1"
SCHEMA_FOURTH_WAVE_MANIFEST = "cere.fourth_wave.manifest/v1"

DEFAULT_NAS_DIR = Path(
    os.environ.get("CERE_NAS_DIR", "/mnt/nas/Models/hf-research")
)
DEFAULT_CERE_MATH_BIN = Path(
    os.environ.get(
        "CERE_MATH_BIN",
        "/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math",
    )
)
DEFAULT_MODEL_DESCRIPTOR_DIR = Path(
    os.environ.get(
        "CERE_MODEL_DESCRIPTOR_DIR",
        "/home/cklaus/projects/aicoding/cere/ai-cere/executor/models",
    )
)
DEFAULT_DESCRIPTORS: tuple[str, ...] = (
    "inkling-2-mini.json",
    "qwen38-flash-next.json",
    "dice-8b.json",
)
DEFAULT_HW_PROFILES: tuple[str, ...] = (
    "blackwell_sm120",
    "rtx5090",
    "rdna3_evo",
)

PROJECTOR_MAX_NORM_RATIO_DRIFT = 0.05
PROJECTOR_MAX_SUBSPACE_DRIFT = 0.05
PROJECTOR_VISION_WEIGHTS_FROZEN = True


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
    """Return human-readable Eastern Time string (e.g., ``2026-12-05 08:30:00 EST (ET)``)."""
    return et_now().strftime("%Y-%m-%d %H:%M:%S %Z (ET)")


def sha256_bytes(data: bytes) -> str:
    """Return ``sha256:<hex>`` digest for raw bytes."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return ``sha256:<hex>`` digest for a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text to ``path`` via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    """Atomically write canonical pretty-printed JSON to ``path``."""
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    return atomic_write_text(path, rendered)


def _canonical_model_id(filename: str) -> str:
    """Extract canonical model identifier from ``<model>.audit.json`` or ``*.static_profile.json``."""
    for suffix in (".static_profile.json", ".audit.json", ".json"):
        if filename.endswith(suffix):
            return filename[: -len(suffix)]
    return Path(filename).stem


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


# ===========================================================================
# SIGNAL #1 — Multimodal Vision/Audio -> Code Grounding
# ===========================================================================


@dataclass(frozen=True)
class ProjectorAlignmentInvariants:
    """Fail-closed cross-modal projector alignment contract."""

    max_norm_ratio_drift: float = PROJECTOR_MAX_NORM_RATIO_DRIFT
    max_subspace_drift: float = PROJECTOR_MAX_SUBSPACE_DRIFT
    vision_weights_frozen: bool = PROJECTOR_VISION_WEIGHTS_FROZEN
    audio_weights_frozen: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProjectorAlignmentVerdict:
    """Structured verdict returned by ``verify_projector_alignment``."""

    passed: bool
    status: str
    norm_ratio_drift: float
    subspace_drift: float
    vision_weights_frozen: bool
    audio_weights_frozen: bool
    invariants: dict[str, Any]
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_projector_alignment(
    *,
    norm_ratio_drift: float | None = None,
    pre_norm: float | None = None,
    post_norm: float | None = None,
    subspace_drift: float = 0.0,
    vision_weights_frozen: bool = True,
    audio_weights_frozen: bool = True,
    invariants: ProjectorAlignmentInvariants | None = None,
) -> ProjectorAlignmentVerdict:
    """Verify cross-modal projector alignment against fail-closed invariants.

    Either ``norm_ratio_drift`` or both ``pre_norm`` and ``post_norm`` must be
    supplied. Any non-finite value, negative drift, drift exceeding ``0.05``,
    or unfrozen vision/audio encoder weights fails closed.
    """
    inv = invariants or ProjectorAlignmentInvariants()
    violations: list[str] = []

    computed_norm_drift: float
    if norm_ratio_drift is not None:
        computed_norm_drift = float(norm_ratio_drift)
    elif pre_norm is not None and post_norm is not None:
        if not (math.isfinite(pre_norm) and math.isfinite(post_norm)) or pre_norm <= 0.0:
            computed_norm_drift = float("inf")
            violations.append(
                f"invalid_projector_norms: pre_norm={pre_norm!r}, post_norm={post_norm!r}"
            )
        else:
            computed_norm_drift = abs((post_norm / pre_norm) - 1.0)
    else:
        computed_norm_drift = float("inf")
        violations.append("missing_norm_ratio_drift_measurement")

    if not math.isfinite(computed_norm_drift) or computed_norm_drift < 0.0:
        violations.append(
            f"non_finite_or_negative_norm_ratio_drift: {computed_norm_drift!r}"
        )
    elif computed_norm_drift > inv.max_norm_ratio_drift:
        violations.append(
            f"norm_ratio_drift {computed_norm_drift:.6f} exceeds max_norm_ratio_drift "
            f"{inv.max_norm_ratio_drift:.6f}"
        )

    subspace_val = float(subspace_drift)
    if not math.isfinite(subspace_val) or subspace_val < 0.0:
        violations.append(f"non_finite_or_negative_subspace_drift: {subspace_val!r}")
    elif subspace_val > inv.max_subspace_drift:
        violations.append(
            f"subspace_drift {subspace_val:.6f} exceeds max_subspace_drift "
            f"{inv.max_subspace_drift:.6f}"
        )

    if inv.vision_weights_frozen and not vision_weights_frozen:
        violations.append("vision_weights_unfrozen: vision_weights_frozen must be True")

    if inv.audio_weights_frozen and not audio_weights_frozen:
        violations.append("audio_weights_unfrozen: audio_weights_frozen must be True")

    passed = len(violations) == 0
    return ProjectorAlignmentVerdict(
        passed=passed,
        status="verified" if passed else "rejected_fail_closed",
        norm_ratio_drift=round(computed_norm_drift, 6)
        if math.isfinite(computed_norm_drift)
        else -1.0,
        subspace_drift=round(subspace_val, 6) if math.isfinite(subspace_val) else -1.0,
        vision_weights_frozen=bool(vision_weights_frozen),
        audio_weights_frozen=bool(audio_weights_frozen),
        invariants=inv.to_dict(),
        violations=violations,
    )


class MultimodalCodeGroundingHarvester:
    """Signal #1: Inventories vision/audio towers and multimodal coding contracts."""

    def __init__(
        self,
        nas_dir: Path = DEFAULT_NAS_DIR,
        invariants: ProjectorAlignmentInvariants | None = None,
    ) -> None:
        self.nas_dir = Path(nas_dir)
        self.profiles_dir = self.nas_dir / "profiles"
        self.invariants = invariants or ProjectorAlignmentInvariants()

    @staticmethod
    def verify_projector_alignment(
        *,
        norm_ratio_drift: float | None = None,
        pre_norm: float | None = None,
        post_norm: float | None = None,
        subspace_drift: float = 0.0,
        vision_weights_frozen: bool = True,
        audio_weights_frozen: bool = True,
        invariants: ProjectorAlignmentInvariants | None = None,
    ) -> ProjectorAlignmentVerdict:
        return verify_projector_alignment(
            norm_ratio_drift=norm_ratio_drift,
            pre_norm=pre_norm,
            post_norm=post_norm,
            subspace_drift=subspace_drift,
            vision_weights_frozen=vision_weights_frozen,
            audio_weights_frozen=audio_weights_frozen,
            invariants=invariants,
        )

    @staticmethod
    def _derive_multimodal_capabilities(
        *,
        raw_caps: set[str],
        has_vision: bool,
        has_audio: bool,
        tensor_names: Sequence[str],
    ) -> list[str]:
        derived = set(raw_caps)
        joined_tensors = " ".join(tensor_names).lower()

        if has_vision:
            derived.add("vit_vision_encoder")
        if has_audio:
            derived.add("conformer_audio_encoder")
        if any(
            tok in joined_tensors
            for tok in ("merger", "mm_projector", "multi_modal_projector", "patch_merge")
        ) or "vision_patch_merge_mlp" in raw_caps:
            derived.add("vision_patch_merge_mlp")
        if (
            "qk_l2_clipping" in raw_caps
            or "activation_range_clipping" in raw_caps
            or "softcap" in joined_tensors
        ):
            derived.add("activation_range_clipping")

        return sorted(derived)

    @staticmethod
    def _extract_tower_from_audit_subsystem(
        sub: Mapping[str, Any],
    ) -> dict[str, Any]:
        total_bytes = int(sub.get("total_bytes", 0))
        layer_indices = list(sub.get("layer_indices", []))
        return {
            "source": "audit.json",
            "subsystem": str(sub.get("subsystem", "")),
            "tensor_count": int(sub.get("tensor_count", 0)),
            "total_bytes": total_bytes,
            "total_mib": round(total_bytes / (1024.0 * 1024.0), 3),
            "dtypes": sorted({str(d) for d in sub.get("dtypes", [])}),
            "dtype_counts": dict(sub.get("dtype_counts", {})),
            "layer_count": len(layer_indices),
            "layer_indices": layer_indices,
            "capabilities_unlocked": sorted(
                {str(c) for c in sub.get("capabilities_unlocked", [])}
            ),
        }

    @staticmethod
    def _extract_tower_from_static_subsystem(
        sub: Mapping[str, Any],
    ) -> dict[str, Any]:
        total_bytes = int(sub.get("total_bytes", 0))
        return {
            "source": "static_profile.json",
            "subsystem": str(sub.get("subsystem", "")),
            "tensor_count": int(sub.get("tensor_count", 0)),
            "total_bytes": total_bytes,
            "total_mib": round(total_bytes / (1024.0 * 1024.0), 3),
            "dtypes": sorted({str(d) for d in sub.get("dtypes", [])}),
            "precisions": sorted({str(p) for p in sub.get("precisions", [])}),
            "layer_count": int(sub.get("layer_count", 0)),
            "capabilities_unlocked": [],
        }

    def build_task_schemas(self) -> list[dict[str, Any]]:
        """Return verifiable multimodal-to-code grounding task schemas."""
        inv_dict = self.invariants.to_dict()
        return [
            {
                "task_id": "ui_screenshot_diff",
                "title": "UI Screenshot Diff to Minimal Frontend Patch",
                "modalities": ["vision_encoder", "code_ast"],
                "required_capabilities": [
                    "vit_vision_encoder",
                    "vision_patch_merge_mlp",
                ],
                "input_schema": {
                    "before_image_png_sha256": "string",
                    "after_target_image_png_sha256": "string",
                    "dom_snapshot_json": "object",
                    "editable_source_files": "list[string]",
                },
                "output_schema": {
                    "unified_diff": "string",
                    "visual_defect_localization": "list[object]",
                    "confidence": "float[0,1]",
                },
                "verification_contract": {
                    "pixel_ssim_min": 0.985,
                    "dom_layout_assertions_pass": True,
                    "frontend_build_and_tests_pass": True,
                    "projector_alignment": inv_dict,
                },
            },
            {
                "task_id": "terminal_traceback_image",
                "title": "Terminal Traceback Screenshot (+ Optional Voice Note) to Root-Cause Patch",
                "modalities": ["vision_encoder", "audio_encoder", "code_ast"],
                "required_capabilities": [
                    "vit_vision_encoder",
                    "conformer_audio_encoder",
                ],
                "input_schema": {
                    "terminal_screenshot_png_sha256": "string",
                    "optional_audio_clip_wav_sha256": "string|null",
                    "repo_head_sha": "string",
                    "candidate_files": "list[string]",
                },
                "output_schema": {
                    "root_cause_frame": "file:line:symbol",
                    "regression_test_diff": "string",
                    "fix_patch_diff": "string",
                },
                "verification_contract": {
                    "repro_test_fails_before_patch": True,
                    "repro_test_passes_after_patch": True,
                    "zero_unintended_file_mutations": True,
                    "projector_alignment": inv_dict,
                },
            },
            {
                "task_id": "architecture_diagram_to_code",
                "title": "Architecture Diagram to Typed Module Graph & Contract Tests",
                "modalities": ["vision_encoder", "audio_encoder", "code_ast"],
                "required_capabilities": [
                    "vit_vision_encoder",
                    "activation_range_clipping",
                ],
                "input_schema": {
                    "diagram_image_png_sha256": "string",
                    "optional_walkthrough_audio_sha256": "string|null",
                    "target_language": "python|rust|typescript",
                    "boundary_constraints": "object",
                },
                "output_schema": {
                    "component_graph_json": "object",
                    "generated_module_files": "map[path,source]",
                    "contract_test_files": "map[path,source]",
                },
                "verification_contract": {
                    "graph_edge_isomorphism_verified": True,
                    "static_typecheck_passes": True,
                    "contract_tests_pass": True,
                    "projector_alignment": inv_dict,
                },
            },
        ]

    def harvest(self) -> dict[str, Any]:
        """Scan ``<nas_dir>/profiles/*.audit.json`` and ``*.static_profile.json``."""
        audit_files = (
            sorted(self.profiles_dir.glob("*.audit.json"))
            if self.profiles_dir.exists()
            else []
        )
        static_files = (
            sorted(self.profiles_dir.glob("*.static_profile.json"))
            if self.profiles_dir.exists()
            else []
        )

        models: dict[str, dict[str, Any]] = {}

        for audit_path in audit_files:
            model_id = _canonical_model_id(audit_path.name)
            data = json.loads(audit_path.read_text(encoding="utf-8"))
            profile = data.get("detected_profile", {})
            entry = models.setdefault(
                model_id,
                {
                    "model_id": model_id,
                    "inferred_family": profile.get("inferred_family", "unknown"),
                    "sources": [],
                    "vision_encoder": None,
                    "audio_encoder": None,
                    "raw_capabilities": set(),
                    "tensor_names": [],
                    "projector_tensors": [],
                },
            )
            entry["sources"].append(audit_path.name)
            if profile.get("inferred_family"):
                entry["inferred_family"] = profile["inferred_family"]
            entry["raw_capabilities"].update(
                str(c) for c in data.get("capabilities_unlocked", [])
            )

            for sub in data.get("subsystems", []):
                sub_name = str(sub.get("subsystem", ""))
                if sub_name == "vision_encoder":
                    entry["vision_encoder"] = self._extract_tower_from_audit_subsystem(sub)
                    entry["raw_capabilities"].update(
                        entry["vision_encoder"]["capabilities_unlocked"]
                    )
                elif sub_name == "audio_encoder":
                    entry["audio_encoder"] = self._extract_tower_from_audit_subsystem(sub)
                    entry["raw_capabilities"].update(
                        entry["audio_encoder"]["capabilities_unlocked"]
                    )

        for static_path in static_files:
            model_id = _canonical_model_id(static_path.name)
            data = json.loads(static_path.read_text(encoding="utf-8"))
            arch = data.get("architecture", {})
            entry = models.setdefault(
                model_id,
                {
                    "model_id": model_id,
                    "inferred_family": arch.get("inferred_family", "unknown"),
                    "sources": [],
                    "vision_encoder": None,
                    "audio_encoder": None,
                    "raw_capabilities": set(),
                    "tensor_names": [],
                    "projector_tensors": [],
                },
            )
            entry["sources"].append(static_path.name)
            if entry["inferred_family"] == "unknown" and arch.get("inferred_family"):
                entry["inferred_family"] = arch["inferred_family"]

            arch_subs = arch.get("subsystems", [])
            if isinstance(arch_subs, list):
                for sub in arch_subs:
                    if not isinstance(sub, dict):
                        continue
                    sub_name = str(sub.get("subsystem", ""))
                    if sub_name == "vision_encoder" and entry["vision_encoder"] is None:
                        entry["vision_encoder"] = self._extract_tower_from_static_subsystem(sub)
                    elif sub_name == "audio_encoder" and entry["audio_encoder"] is None:
                        entry["audio_encoder"] = self._extract_tower_from_static_subsystem(sub)

            for mp in data.get("matrix_profiles", []):
                tname = str(mp.get("tensor_name", ""))
                entry["tensor_names"].append(tname)
                if mp.get("subsystem") in ("vision_encoder", "audio_encoder") or any(
                    tok in tname.lower()
                    for tok in ("merger", "projector", "visual", "vision", "audio")
                ):
                    entry["projector_tensors"].append(
                        {
                            "tensor_name": tname,
                            "subsystem": mp.get("subsystem"),
                            "rows": mp.get("rows"),
                            "cols": mp.get("cols"),
                            "l2_norm": round(_safe_float(mp.get("l2_norm")), 6),
                            "stable_rank": round(_safe_float(mp.get("stable_rank")), 6),
                            "outlier_fraction_6sigma": round(
                                _safe_float(mp.get("outlier_fraction_6sigma")), 8
                            ),
                        }
                    )

        inventory: list[dict[str, Any]] = []
        multimodal_models = 0
        vision_model_ids: list[str] = []
        audio_model_ids: list[str] = []
        total_vision_bytes = 0
        total_audio_bytes = 0
        all_multimodal_caps: set[str] = set()

        for model_id in sorted(models):
            raw = models[model_id]
            has_vision = raw["vision_encoder"] is not None
            has_audio = raw["audio_encoder"] is not None
            caps = self._derive_multimodal_capabilities(
                raw_caps=raw["raw_capabilities"],
                has_vision=has_vision,
                has_audio=has_audio,
                tensor_names=raw["tensor_names"],
            )
            mm_caps = sorted(
                c
                for c in caps
                if any(
                    tok in c
                    for tok in (
                        "vision",
                        "vit",
                        "audio",
                        "conformer",
                        "multimodal",
                        "clipping",
                        "patch_merge",
                    )
                )
            )
            if has_vision or has_audio:
                multimodal_models += 1
                all_multimodal_caps.update(mm_caps)
            if has_vision:
                vision_model_ids.append(model_id)
                total_vision_bytes += int(raw["vision_encoder"]["total_bytes"])
            if has_audio:
                audio_model_ids.append(model_id)
                total_audio_bytes += int(raw["audio_encoder"]["total_bytes"])

            modalities = ["text"]
            if has_vision:
                modalities.append("vision")
            if has_audio:
                modalities.append("audio")

            inventory.append(
                {
                    "model_id": model_id,
                    "inferred_family": raw["inferred_family"],
                    "sources": sorted(raw["sources"]),
                    "modalities": modalities,
                    "has_vision_encoder": has_vision,
                    "has_audio_encoder": has_audio,
                    "vision_encoder": raw["vision_encoder"],
                    "audio_encoder": raw["audio_encoder"],
                    "multimodal_capabilities": mm_caps,
                    "projector_tensors": raw["projector_tensors"],
                }
            )

        baseline_alignment = verify_projector_alignment(
            norm_ratio_drift=0.012,
            subspace_drift=0.018,
            vision_weights_frozen=True,
            audio_weights_frozen=True,
            invariants=self.invariants,
        )

        return {
            "schema": SCHEMA_MULTIMODAL_GROUNDING,
            "generated_at_et": et_now_iso(),
            "nas_profiles_dir": str(self.profiles_dir),
            "summary": {
                "models_scanned": len(inventory),
                "multimodal_models": multimodal_models,
                "vision_enabled_models": vision_model_ids,
                "audio_enabled_models": audio_model_ids,
                "total_vision_encoder_bytes": total_vision_bytes,
                "total_vision_encoder_mib": round(
                    total_vision_bytes / (1024.0 * 1024.0), 3
                ),
                "total_audio_encoder_bytes": total_audio_bytes,
                "total_audio_encoder_mib": round(
                    total_audio_bytes / (1024.0 * 1024.0), 3
                ),
                "discovered_multimodal_capabilities": sorted(all_multimodal_caps),
            },
            "projector_alignment_invariants": self.invariants.to_dict(),
            "reference_projector_alignment_check": baseline_alignment.to_dict(),
            "task_schemas": self.build_task_schemas(),
            "model_inventory": inventory,
        }


# ===========================================================================
# SIGNAL #2 — Multi-Agent Delegation & Conflict-Resolution Protocols
# ===========================================================================


@dataclass
class ShardingVerificationResult:
    """Formal mathematical verification receipt for a multi-worker sharding plan."""

    valid: bool
    status: str
    worker_count: int
    write_set_disjoint: bool
    dag_acyclic: bool
    worktree_isolation_compliant: bool
    write_set_conflicts: list[dict[str, Any]] = field(default_factory=list)
    cycle_nodes: list[str] = field(default_factory=list)
    unknown_dependencies: list[dict[str, str]] = field(default_factory=list)
    worktree_violations: list[str] = field(default_factory=list)
    topological_order: list[str] = field(default_factory=list)
    execution_waves: list[list[str]] = field(default_factory=list)
    atomic_merge_order: list[dict[str, Any]] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_repo_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    is_dir = cleaned.endswith("/") and cleaned != "/"
    norm = posixpath.normpath(cleaned)
    if norm == ".":
        norm = ""
    if is_dir and norm:
        return norm + "/"
    return norm


def _paths_overlap(path_a: str, path_b: str) -> bool:
    """Return True if two normalized repo paths refer to the same file or nested subtree."""
    if not path_a or not path_b:
        return False
    a = path_a.rstrip("/")
    b = path_b.rstrip("/")
    if a == b:
        return True
    if path_a.endswith("/") and b.startswith(a + "/"):
        return True
    if path_b.endswith("/") and a.startswith(b + "/"):
        return True
    return False


def verify_sharding_plan(
    workers: Sequence[Mapping[str, Any]],
    *,
    allow_sequential_handoff: bool = False,
) -> ShardingVerificationResult:
    """Formally verify a multi-worker delegation & sharding plan.

    Checks:
    1. Unique worker IDs and valid dependency references.
    2. DAG topological acyclicity via Kahn's algorithm (deterministic order + waves).
    3. Strict pairwise write-set disjointness (exact path + directory-prefix overlap).
    4. Worktree isolation compliance (no shared worktree path, branch, or explicit
       ``isolated_worktree=False``).
    5. Deterministic atomic merge-order planning.
    """
    violations: list[str] = []
    if not workers:
        return ShardingVerificationResult(
            valid=False,
            status="rejected_fail_closed",
            worker_count=0,
            write_set_disjoint=True,
            dag_acyclic=True,
            worktree_isolation_compliant=True,
            violations=["empty_sharding_plan: at least one worker is required"],
        )

    parsed: dict[str, dict[str, Any]] = {}
    worker_ids: list[str] = []
    for idx, raw_worker in enumerate(workers):
        wid = str(
            raw_worker.get("worker_id")
            or raw_worker.get("id")
            or raw_worker.get("name")
            or ""
        ).strip()
        if not wid:
            violations.append(f"worker_index_{idx}_missing_worker_id")
            wid = f"__unnamed_{idx}"
        if wid in parsed:
            violations.append(f"duplicate_worker_id: {wid}")
            continue

        raw_writes = (
            raw_worker.get("write_set")
            if "write_set" in raw_worker
            else raw_worker.get("write_files", raw_worker.get("mutable_files", []))
        )
        write_set = sorted(
            {_normalize_repo_path(str(p)) for p in (raw_writes or []) if str(p).strip()}
        )
        raw_deps = raw_worker.get("depends_on", []) or []
        depends_on = sorted({str(d).strip() for d in raw_deps if str(d).strip()})
        parsed[wid] = {
            "worker_id": wid,
            "write_set": write_set,
            "read_set": sorted(
                {
                    _normalize_repo_path(str(p))
                    for p in (raw_worker.get("read_set", []) or [])
                    if str(p).strip()
                }
            ),
            "depends_on": depends_on,
            "worktree_path": raw_worker.get("worktree_path"),
            "branch": raw_worker.get("branch"),
            "isolated_worktree": raw_worker.get("isolated_worktree"),
            "verification_cmd": raw_worker.get("verification_cmd", "pytest -v"),
        }
        worker_ids.append(wid)

    # 1. Dependency reference validation + Kahn's algorithm for DAG acyclicity
    unknown_deps: list[dict[str, str]] = []
    indegree: dict[str, int] = {wid: 0 for wid in worker_ids}
    dependents: dict[str, list[str]] = {wid: [] for wid in worker_ids}

    for wid in worker_ids:
        for dep in parsed[wid]["depends_on"]:
            if dep not in parsed:
                unknown_deps.append({"worker_id": wid, "missing_dependency": dep})
                violations.append(f"unknown_dependency: {wid} depends on missing {dep}")
            else:
                dependents[dep].append(wid)
                indegree[wid] += 1

    # Kahn's algorithm with deterministic lexicographic min-heap + wave tracking
    ready_heap: list[str] = [wid for wid, deg in indegree.items() if deg == 0]
    heapq.heapify(ready_heap)
    topo_order: list[str] = []
    execution_waves: list[list[str]] = []

    while ready_heap:
        current_wave: list[str] = []
        while ready_heap:
            current_wave.append(heapq.heappop(ready_heap))
        execution_waves.append(current_wave)
        next_ready: list[str] = []
        for node in current_wave:
            topo_order.append(node)
            for nxt in sorted(dependents[node]):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    next_ready.append(nxt)
        for nxt in next_ready:
            heapq.heappush(ready_heap, nxt)

    cycle_nodes = sorted(wid for wid in worker_ids if wid not in set(topo_order))
    dag_acyclic = len(cycle_nodes) == 0 and len(unknown_deps) == 0
    if cycle_nodes:
        violations.append(
            f"dependency_cycle_detected: cyclic_workers={cycle_nodes}"
        )

    # Compute reachability to distinguish concurrent vs. sequential worker pairs
    ancestors: dict[str, set[str]] = {wid: set() for wid in worker_ids}
    for node in topo_order:
        anc: set[str] = set()
        for dep in parsed[node]["depends_on"]:
            if dep in ancestors:
                anc.add(dep)
                anc.update(ancestors[dep])
        ancestors[node] = anc

    # 2. Strict pairwise write-set disjointness
    write_set_conflicts: list[dict[str, Any]] = []
    sorted_ids = sorted(worker_ids)
    for i in range(len(sorted_ids)):
        wa = sorted_ids[i]
        writes_a = parsed[wa]["write_set"]
        for j in range(i + 1, len(sorted_ids)):
            wb = sorted_ids[j]
            writes_b = parsed[wb]["write_set"]
            overlaps: list[str] = []
            for pa in writes_a:
                for pb in writes_b:
                    if _paths_overlap(pa, pb):
                        overlaps.append(pa if pa == pb else f"{pa} <-> {pb}")
            if overlaps:
                is_sequential = (wa in ancestors.get(wb, set())) or (
                    wb in ancestors.get(wa, set())
                )
                is_concurrent = not is_sequential
                if is_concurrent or not allow_sequential_handoff:
                    write_set_conflicts.append(
                        {
                            "worker_a": wa,
                            "worker_b": wb,
                            "overlapping_paths": sorted(set(overlaps)),
                            "concurrent": is_concurrent,
                        }
                    )
                    violations.append(
                        f"write_set_overlap: {wa} & {wb} share {sorted(set(overlaps))}"
                    )

    write_set_disjoint = len(write_set_conflicts) == 0

    # 3. Worktree isolation compliance
    worktree_violations: list[str] = []
    seen_worktrees: dict[str, str] = {}
    seen_branches: dict[str, str] = {}
    forbidden_branches = {"main", "master", "origin/main", "origin/master"}

    for wid in sorted_ids:
        w = parsed[wid]
        iso_flag = w["isolated_worktree"]
        wt = w["worktree_path"]
        br = w["branch"]

        if iso_flag is False:
            worktree_violations.append(
                f"worker {wid} has isolated_worktree=False (shared checkout forbidden)"
            )

        if wt is not None:
            wt_str = str(wt).strip()
            if not wt_str or wt_str in (".", "./"):
                worktree_violations.append(
                    f"worker {wid} has non-isolated worktree_path={wt!r}"
                )
            elif wt_str in seen_worktrees:
                worktree_violations.append(
                    f"shared_worktree_path: {wid} and {seen_worktrees[wt_str]} both use {wt_str}"
                )
            else:
                seen_worktrees[wt_str] = wid

        if br is not None:
            br_str = str(br).strip()
            if not br_str or br_str in forbidden_branches:
                worktree_violations.append(
                    f"worker {wid} uses protected or empty branch={br!r}"
                )
            elif br_str in seen_branches:
                worktree_violations.append(
                    f"shared_branch: {wid} and {seen_branches[br_str]} both use {br_str}"
                )
            else:
                seen_branches[br_str] = wid

    worktree_isolation_compliant = len(worktree_violations) == 0
    violations.extend(worktree_violations)

    # 4. Atomic merge-order plan (emitted only when acyclic)
    atomic_merge_order: list[dict[str, Any]] = []
    if dag_acyclic:
        for step_idx, wid in enumerate(topo_order, start=1):
            w = parsed[wid]
            atomic_merge_order.append(
                {
                    "step": step_idx,
                    "worker_id": wid,
                    "branch": w["branch"] or f"feat/{wid}",
                    "worktree_path": w["worktree_path"] or f"/tmp/wt-{wid}",
                    "depends_on": w["depends_on"],
                    "write_set_count": len(w["write_set"]),
                    "merge_strategy": "squash",
                    "delete_branch_on_merge": True,
                    "pre_merge_gate": w["verification_cmd"],
                }
            )

    valid = (
        write_set_disjoint
        and dag_acyclic
        and worktree_isolation_compliant
        and len(violations) == 0
    )

    return ShardingVerificationResult(
        valid=valid,
        status="verified" if valid else "rejected_fail_closed",
        worker_count=len(worker_ids),
        write_set_disjoint=write_set_disjoint,
        dag_acyclic=dag_acyclic,
        worktree_isolation_compliant=worktree_isolation_compliant,
        write_set_conflicts=write_set_conflicts,
        cycle_nodes=cycle_nodes,
        unknown_dependencies=unknown_deps,
        worktree_violations=worktree_violations,
        topological_order=topo_order if dag_acyclic else [],
        execution_waves=execution_waves if dag_acyclic else [],
        atomic_merge_order=atomic_merge_order,
        violations=violations,
    )


class MultiAgentProtocolHarvester:
    """Signal #2: Verifies multi-worker sharding plans and emits swarm protocols."""

    @staticmethod
    def verify_sharding_plan(
        workers: Sequence[Mapping[str, Any]],
        *,
        allow_sequential_handoff: bool = False,
    ) -> ShardingVerificationResult:
        return verify_sharding_plan(
            workers, allow_sequential_handoff=allow_sequential_handoff
        )

    @staticmethod
    def build_conflict_recovery_fsm() -> dict[str, Any]:
        """Return deterministic conflict-resolution finite state machine."""
        return {
            "initial_state": "PLANNING",
            "terminal_states": ["COMPLETED", "ABORTED_FAIL_CLOSED"],
            "states": [
                "PLANNING",
                "VERIFYING_SHARDING",
                "EXECUTING_ISOLATED",
                "VERIFYING_GATES",
                "MERGING_ATOMIC",
                "CONFLICT_DETECTED",
                "REBASE_OR_RESCOPE",
                "QUARANTINED_ROLLBACK",
                "COMPLETED",
                "ABORTED_FAIL_CLOSED",
            ],
            "transitions": [
                {
                    "from": "PLANNING",
                    "to": "VERIFYING_SHARDING",
                    "trigger": "plan_submitted",
                    "guard": "worker_count >= 1",
                },
                {
                    "from": "VERIFYING_SHARDING",
                    "to": "EXECUTING_ISOLATED",
                    "trigger": "sharding_verified",
                    "guard": "write_set_disjoint AND dag_acyclic AND worktree_isolation_compliant",
                },
                {
                    "from": "VERIFYING_SHARDING",
                    "to": "ABORTED_FAIL_CLOSED",
                    "trigger": "sharding_rejected",
                    "guard": "NOT write_set_disjoint OR NOT dag_acyclic OR NOT worktree_isolation_compliant",
                },
                {
                    "from": "EXECUTING_ISOLATED",
                    "to": "VERIFYING_GATES",
                    "trigger": "wave_workers_finished",
                    "guard": "all_wave_workers_clean_diff_within_declared_write_set",
                },
                {
                    "from": "EXECUTING_ISOLATED",
                    "to": "CONFLICT_DETECTED",
                    "trigger": "write_boundary_breach_or_rebase_conflict",
                    "guard": "mutated_file_outside_write_set OR git_merge_tree_conflict",
                },
                {
                    "from": "VERIFYING_GATES",
                    "to": "MERGING_ATOMIC",
                    "trigger": "tests_and_invariants_passed",
                    "guard": "all_required_tests_green",
                },
                {
                    "from": "VERIFYING_GATES",
                    "to": "QUARANTINED_ROLLBACK",
                    "trigger": "gate_failed",
                    "guard": "test_or_invariant_failure",
                },
                {
                    "from": "CONFLICT_DETECTED",
                    "to": "REBASE_OR_RESCOPE",
                    "trigger": "retry_budget_available",
                    "guard": "conflict_retries < 2 AND conflict_scope_narrowable",
                },
                {
                    "from": "CONFLICT_DETECTED",
                    "to": "QUARANTINED_ROLLBACK",
                    "trigger": "unresolvable_conflict",
                    "guard": "conflict_retries >= 2 OR invariant_violation",
                },
                {
                    "from": "REBASE_OR_RESCOPE",
                    "to": "VERIFYING_SHARDING",
                    "trigger": "plan_rescoped",
                    "guard": "updated_write_sets_submitted",
                },
                {
                    "from": "MERGING_ATOMIC",
                    "to": "COMPLETED",
                    "trigger": "all_steps_merged",
                    "guard": "all_atomic_merge_steps_squashed_and_worktrees_cleaned",
                },
                {
                    "from": "MERGING_ATOMIC",
                    "to": "CONFLICT_DETECTED",
                    "trigger": "upstream_main_moved_with_conflict",
                    "guard": "squash_merge_conflict",
                },
                {
                    "from": "QUARANTINED_ROLLBACK",
                    "to": "ABORTED_FAIL_CLOSED",
                    "trigger": "worktrees_preserved_for_audit_and_main_untouched",
                    "guard": "main_branch_clean",
                },
            ],
            "invariants": {
                "never_force_push_main": True,
                "never_mutate_sibling_worktree": True,
                "strict_write_set_enforcement": True,
                "require_kahn_dag_acyclicity": True,
            },
        }

    def build_verified_templates(self) -> list[dict[str, Any]]:
        """Build and formally verify reusable micode/swarm delegation templates."""
        raw_templates = [
            {
                "template_id": "micode_disjoint_feature_swarm",
                "description": (
                    "Four-worker disjoint feature swarm with isolated worktrees and "
                    "two-wave Kahn topological merge ordering."
                ),
                "workers": [
                    {
                        "worker_id": "core_engine",
                        "write_set": ["src/core/engine.py", "src/core/contracts.py"],
                        "read_set": ["src/core/__init__.py"],
                        "depends_on": [],
                        "worktree_path": "/tmp/wt-micode-core-engine",
                        "branch": "feat/micode-core-engine",
                        "isolated_worktree": True,
                        "verification_cmd": "pytest -v tests/test_core_engine.py",
                    },
                    {
                        "worker_id": "cli_adapter",
                        "write_set": ["src/cli/entrypoint.py"],
                        "read_set": ["src/core/contracts.py"],
                        "depends_on": ["core_engine"],
                        "worktree_path": "/tmp/wt-micode-cli-adapter",
                        "branch": "feat/micode-cli-adapter",
                        "isolated_worktree": True,
                        "verification_cmd": "pytest -v tests/test_cli_adapter.py",
                    },
                    {
                        "worker_id": "property_tests",
                        "write_set": ["tests/test_core_invariants.py"],
                        "read_set": ["src/core/contracts.py"],
                        "depends_on": ["core_engine"],
                        "worktree_path": "/tmp/wt-micode-property-tests",
                        "branch": "feat/micode-property-tests",
                        "isolated_worktree": True,
                        "verification_cmd": "pytest -v tests/test_core_invariants.py",
                    },
                    {
                        "worker_id": "release_docs",
                        "write_set": ["docs/architecture_notes.md"],
                        "read_set": ["src/cli/entrypoint.py"],
                        "depends_on": ["cli_adapter", "property_tests"],
                        "worktree_path": "/tmp/wt-micode-release-docs",
                        "branch": "feat/micode-release-docs",
                        "isolated_worktree": True,
                        "verification_cmd": "python3 -m py_compile src/core/engine.py",
                    },
                ],
            },
            {
                "template_id": "cere_fourth_wave_parallel_harvest",
                "description": (
                    "Four concurrent signal harvesters followed by a Wave-2 manifest "
                    "and report synthesizer."
                ),
                "workers": [
                    {
                        "worker_id": "sig1_multimodal",
                        "write_set": ["artifacts/multimodal_code_grounding.json"],
                        "depends_on": [],
                        "worktree_path": "/tmp/wt-cere-sig1",
                        "branch": "feat/cere-sig1-multimodal",
                        "isolated_worktree": True,
                    },
                    {
                        "worker_id": "sig2_protocols",
                        "write_set": ["artifacts/multi_agent_protocols.json"],
                        "depends_on": [],
                        "worktree_path": "/tmp/wt-cere-sig2",
                        "branch": "feat/cere-sig2-protocols",
                        "isolated_worktree": True,
                    },
                    {
                        "worker_id": "sig3_init_scaling",
                        "write_set": ["artifacts/empirical_init_scaling_laws.json"],
                        "depends_on": [],
                        "worktree_path": "/tmp/wt-cere-sig3",
                        "branch": "feat/cere-sig3-init-scaling",
                        "isolated_worktree": True,
                    },
                    {
                        "worker_id": "sig4_hw_codesign",
                        "write_set": ["artifacts/hardware_kernel_codesign.json"],
                        "depends_on": [],
                        "worktree_path": "/tmp/wt-cere-sig4",
                        "branch": "feat/cere-sig4-hw-codesign",
                        "isolated_worktree": True,
                    },
                    {
                        "worker_id": "manifest_synthesizer",
                        "write_set": [
                            "artifacts/FOURTH_WAVE_FRONTIER_REPORT.md",
                            "artifacts/fourth_wave_manifest.json",
                        ],
                        "depends_on": [
                            "sig1_multimodal",
                            "sig2_protocols",
                            "sig3_init_scaling",
                            "sig4_hw_codesign",
                        ],
                        "worktree_path": "/tmp/wt-cere-manifest",
                        "branch": "feat/cere-fourth-wave-manifest",
                        "isolated_worktree": True,
                    },
                ],
            },
        ]

        verified_templates: list[dict[str, Any]] = []
        for tpl in raw_templates:
            receipt = verify_sharding_plan(tpl["workers"])
            if not receipt.valid:
                raise RuntimeError(
                    f"Built-in template {tpl['template_id']!r} failed formal verification: "
                    f"{receipt.violations}"
                )
            verified_templates.append(
                {
                    "template_id": tpl["template_id"],
                    "description": tpl["description"],
                    "workers": tpl["workers"],
                    "formal_verification": receipt.to_dict(),
                }
            )
        return verified_templates

    def harvest(self) -> dict[str, Any]:
        """Emit verified delegation protocol templates and conflict-recovery FSM."""
        templates = self.build_verified_templates()
        fsm = self.build_conflict_recovery_fsm()
        return {
            "schema": SCHEMA_MULTI_AGENT_PROTOCOLS,
            "generated_at_et": et_now_iso(),
            "summary": {
                "verified_template_count": len(templates),
                "all_templates_formally_verified": all(
                    t["formal_verification"]["valid"] for t in templates
                ),
                "fsm_state_count": len(fsm["states"]),
                "fsm_transition_count": len(fsm["transitions"]),
            },
            "verification_guarantees": [
                "strict_pairwise_write_set_disjointness",
                "kahn_topological_dag_acyclicity",
                "worktree_isolation_compliance",
                "deterministic_atomic_merge_order",
            ],
            "delegation_templates": templates,
            "conflict_recovery_fsm": fsm,
        }


# ===========================================================================
# SIGNAL #3 — Empirical Initialization & Depth-Scaling Laws
# ===========================================================================


def _fit_ols_line(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    min_x_span: float = 1e-6,
) -> dict[str, Any]:
    """Compute exact closed-form ordinary least squares fit ``y = slope * x + intercept``."""
    n = len(xs)
    if n < 2:
        return {
            "sample_count": n,
            "slope": 0.0,
            "intercept": round(float(ys[0]), 6) if n == 1 else 0.0,
            "r_squared": 0.0,
            "x_span": 0.0,
            "fit_valid": False,
        }
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    x_span = float(np.max(x_arr) - np.min(x_arr))
    x_mean = float(np.mean(x_arr))
    y_mean = float(np.mean(y_arr))
    dx = x_arr - x_mean
    dy = y_arr - y_mean
    denom = float(np.dot(dx, dx))
    if denom <= 1e-12 or x_span < min_x_span:
        return {
            "sample_count": n,
            "slope": 0.0,
            "intercept": round(y_mean, 6),
            "r_squared": 0.0,
            "x_span": round(x_span, 6),
            "fit_valid": False,
        }
    slope = float(np.dot(dx, dy) / denom)
    intercept = y_mean - slope * x_mean
    y_pred = slope * x_arr + intercept
    ss_res = float(np.sum((y_arr - y_pred) ** 2))
    ss_tot = float(np.sum(dy**2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return {
        "sample_count": n,
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "r_squared": round(max(0.0, min(1.0, r_squared)), 6),
        "x_span": round(x_span, 6),
        "fit_valid": True,
    }


def _quantile_summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "p10": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "p10": round(float(np.percentile(arr, 10)), 6),
        "median": round(float(np.median(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "max": round(float(np.max(arr)), 6),
    }


class EmpiricalInitScalingMiner:
    """Signal #3: Mines static checkpoint profiles for init & depth-scaling laws."""

    def __init__(self, nas_dir: Path = DEFAULT_NAS_DIR) -> None:
        self.nas_dir = Path(nas_dir)
        self.profiles_dir = self.nas_dir / "profiles"

    @staticmethod
    def _depth_fraction(
        layer_index: int | None,
        subsystem: str,
        text_layer_count: int,
        vision_layer_count: int,
        draft_layer_count: int,
    ) -> float | None:
        if layer_index is None:
            return None
        if subsystem == "vision_encoder" and vision_layer_count > 1:
            denom = float(vision_layer_count - 1)
        elif subsystem == "speculative_drafter" and draft_layer_count > 1:
            denom = float(draft_layer_count - 1)
        elif text_layer_count > 1:
            denom = float(text_layer_count - 1)
        else:
            return 0.0
        return max(0.0, min(1.0, float(layer_index) / denom))

    def harvest(self) -> dict[str, Any]:
        """Mine all ``*.static_profile.json`` files in ``<nas_dir>/profiles/``."""
        static_files = (
            sorted(self.profiles_dir.glob("*.static_profile.json"))
            if self.profiles_dir.exists()
            else []
        )

        # Accumulators by subsystem
        sub_points: dict[str, list[dict[str, Any]]] = defaultdict(list)
        sub_model_points: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        router_points: list[dict[str, Any]] = []
        router_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
        per_model_summaries: list[dict[str, Any]] = []

        for path in static_files:
            model_id = _canonical_model_id(path.name)
            data = json.loads(path.read_text(encoding="utf-8"))
            arch = data.get("architecture", {})
            text_layers = int(arch.get("text_layer_count", 0) or 0)
            vision_layers = int(arch.get("vision_layer_count", 0) or 0)
            draft_layers = int(arch.get("draft_layer_count", 0) or 0)

            mps = data.get("matrix_profiles", []) or []
            rps = data.get("moe_router_profiles", []) or []

            model_log_norm_xs: list[float] = []
            model_log_norm_ys: list[float] = []
            model_sr_ys: list[float] = []
            model_out6: list[float] = []

            for mp in mps:
                subsystem = str(mp.get("subsystem", "unknown"))
                layer_idx = mp.get("layer_index")
                l2_norm = _safe_float(mp.get("l2_norm"), 0.0)
                if l2_norm <= 0.0:
                    continue
                log_norm = math.log(l2_norm)
                stable_rank = _safe_float(mp.get("stable_rank"), 0.0)
                out6 = _safe_float(mp.get("outlier_fraction_6sigma"), 0.0)
                std_val = _safe_float(mp.get("std"), 0.0)
                cols = max(1, int(mp.get("cols", 1) or 1))
                fan_in_scaled_std = std_val * math.sqrt(float(cols))
                depth_frac = self._depth_fraction(
                    layer_idx if isinstance(layer_idx, int) else None,
                    subsystem,
                    text_layers,
                    vision_layers,
                    draft_layers,
                )

                rec = {
                    "model_id": model_id,
                    "tensor_name": str(mp.get("tensor_name", "")),
                    "subsystem": subsystem,
                    "layer_index": layer_idx,
                    "depth_frac": depth_frac,
                    "l2_norm": l2_norm,
                    "log_norm": log_norm,
                    "stable_rank": stable_rank,
                    "outlier_fraction_6sigma": out6,
                    "fan_in_scaled_std": fan_in_scaled_std,
                }
                sub_points[subsystem].append(rec)
                sub_model_points[subsystem][model_id].append(rec)
                model_out6.append(out6)
                if depth_frac is not None:
                    model_log_norm_xs.append(depth_frac)
                    model_log_norm_ys.append(log_norm)
                    model_sr_ys.append(stable_rank)

            for rp in rps:
                layer_idx = rp.get("layer_index")
                depth_frac = self._depth_fraction(
                    layer_idx if isinstance(layer_idx, int) else None,
                    "moe_router_and_shared_expert",
                    text_layers,
                    vision_layers,
                    draft_layers,
                )
                num_experts = max(2, int(rp.get("num_experts", 2) or 2))
                total_pairs = num_experts * (num_experts - 1) // 2
                redundant_pairs = int(rp.get("redundant_expert_pairs", 0) or 0)
                row_norm_mean = _safe_float(rp.get("expert_row_norm_mean"), 0.0)
                rrec = {
                    "model_id": model_id,
                    "layer_index": layer_idx,
                    "depth_frac": depth_frac,
                    "num_experts": num_experts,
                    "hidden_dim": int(rp.get("hidden_dim", 0) or 0),
                    "expert_row_norm_mean": row_norm_mean,
                    "log_row_norm_mean": math.log(max(row_norm_mean, 1e-12)),
                    "expert_row_norm_std": _safe_float(
                        rp.get("expert_row_norm_std"), 0.0
                    ),
                    "mean_abs_cosine": _safe_float(rp.get("mean_abs_cosine"), 0.0),
                    "max_abs_cosine": _safe_float(rp.get("max_abs_cosine"), 0.0),
                    "redundant_expert_pairs": redundant_pairs,
                    "redundancy_pair_rate": redundant_pairs / float(total_pairs),
                }
                router_points.append(rrec)
                router_by_model[model_id].append(rrec)

            per_model_summaries.append(
                {
                    "model_id": model_id,
                    "inferred_family": arch.get("inferred_family", "unknown"),
                    "text_layer_count": text_layers,
                    "vision_layer_count": vision_layers,
                    "matrices_profiled": len(mps),
                    "moe_routers_profiled": len(rps),
                    "model_log_norm_depth_fit": _fit_ols_line(
                        model_log_norm_xs, model_log_norm_ys
                    ),
                    "model_stable_rank_depth_fit": _fit_ols_line(
                        model_log_norm_xs, model_sr_ys
                    ),
                    "max_outlier_fraction_6sigma": round(max(model_out6), 8)
                    if model_out6
                    else 0.0,
                    "profile_digest": data.get("profile_digest", ""),
                }
            )

        # Aggregate empirical scaling laws per subsystem
        subsystem_laws: dict[str, Any] = {}
        synthesize_priors: dict[str, Any] = {}

        for subsystem in sorted(sub_points):
            pts = sub_points[subsystem]
            layered = [p for p in pts if p["depth_frac"] is not None]
            xs = [float(p["depth_frac"]) for p in layered]
            log_norms = [float(p["log_norm"]) for p in layered]
            srs = [float(p["stable_rank"]) for p in layered]
            all_srs = [float(p["stable_rank"]) for p in pts]
            all_out6 = [float(p["outlier_fraction_6sigma"]) for p in pts]
            all_fan_in_std = [float(p["fan_in_scaled_std"]) for p in pts]

            pooled_norm_fit = _fit_ols_line(xs, log_norms)
            pooled_sr_fit = _fit_ols_line(xs, srs)

            # Fixed-effects (within-model centered) depth slope to remove width offset bias
            fe_xs: list[float] = []
            fe_log_norms: list[float] = []
            fe_srs: list[float] = []
            per_model_slopes: dict[str, float] = {}
            for mid, mpts in sorted(sub_model_points[subsystem].items()):
                mlayered = [p for p in mpts if p["depth_frac"] is not None]
                distinct_depths = {round(float(p["depth_frac"]), 6) for p in mlayered}
                if len(distinct_depths) >= 2:
                    mxs = [float(p["depth_frac"]) for p in mlayered]
                    mys = [float(p["log_norm"]) for p in mlayered]
                    msrs = [float(p["stable_rank"]) for p in mlayered]
                    mfit = _fit_ols_line(mxs, mys)
                    per_model_slopes[mid] = mfit["slope"]
                    y_bar = float(np.mean(mys))
                    sr_bar = float(np.mean(msrs))
                    fe_xs.extend(mxs)
                    fe_log_norms.extend(y - y_bar for y in mys)
                    fe_srs.extend(s - sr_bar for s in msrs)

            centered_norm_fit = _fit_ols_line(fe_xs, fe_log_norms, min_x_span=0.05)
            centered_sr_fit = _fit_ols_line(fe_xs, fe_srs, min_x_span=0.05)

            # Use within-model fixed-effects slope to avoid cross-model width confounding
            if centered_norm_fit["fit_valid"]:
                canonical_norm_slope = centered_norm_fit["slope"]
                depth_fit_status = "within_model_fixed_effects"
            else:
                canonical_norm_slope = 0.0
                depth_fit_status = "insufficient_within_model_depth_span"

            if centered_sr_fit["fit_valid"]:
                canonical_sr_slope = centered_sr_fit["slope"]
            else:
                canonical_sr_slope = 0.0

            early_sr = [p["stable_rank"] for p in layered if float(p["depth_frac"]) < 0.25]
            mid_sr = [
                p["stable_rank"]
                for p in layered
                if 0.25 <= float(p["depth_frac"]) <= 0.75
            ]
            deep_sr = [p["stable_rank"] for p in layered if float(p["depth_frac"]) > 0.75]

            out6_stats = _quantile_summary(all_out6)
            sr_stats = _quantile_summary(all_srs)
            fan_in_stats = _quantile_summary(all_fan_in_std)
            upper_bound_6sigma = round(
                max(out6_stats["p95"] * 1.25, out6_stats["max"] * 1.1, 0.0005), 8
            )

            if upper_bound_6sigma <= 0.002 and sr_stats["median"] >= 8.0:
                recommended_precision = "nvfp4"
            elif upper_bound_6sigma <= 0.005:
                recommended_precision = "mxfp8"
            else:
                recommended_precision = "bf16"

            subsystem_laws[subsystem] = {
                "sample_count": len(pts),
                "layered_sample_count": len(layered),
                "models_contributing": sorted(sub_model_points[subsystem].keys()),
                "depth_fit_status": depth_fit_status,
                "d_log_norm_d_depth_frac": canonical_norm_slope,
                "pooled_log_norm_depth_fit": pooled_norm_fit,
                "within_model_centered_log_norm_fit": centered_norm_fit,
                "per_model_log_norm_slopes": per_model_slopes,
                "stable_rank_trajectory": {
                    "d_stable_rank_d_depth_frac": canonical_sr_slope,
                    "pooled_fit": pooled_sr_fit,
                    "within_model_centered_fit": centered_sr_fit,
                    "early_depth_mean": round(float(np.mean(early_sr)), 4)
                    if early_sr
                    else None,
                    "mid_depth_mean": round(float(np.mean(mid_sr)), 4)
                    if mid_sr
                    else None,
                    "deep_depth_mean": round(float(np.mean(deep_sr)), 4)
                    if deep_sr
                    else None,
                    "distribution": sr_stats,
                },
                "outlier_6sigma_bounds": {
                    "distribution": out6_stats,
                    "fail_closed_upper_bound": upper_bound_6sigma,
                },
                "fan_in_scaled_std_distribution": fan_in_stats,
            }

            synthesize_priors[subsystem] = {
                "init_fan_in_scaled_std": fan_in_stats["median"],
                "depth_log_norm_slope": canonical_norm_slope,
                "depth_scale_formula": (
                    f"scale(depth_frac) = exp({canonical_norm_slope:+.6f} * depth_frac)"
                ),
                "stable_rank_target_band": [sr_stats["p10"], sr_stats["p90"]],
                "stable_rank_depth_slope": canonical_sr_slope,
                "max_outlier_fraction_6sigma": upper_bound_6sigma,
                "recommended_precision_floor": recommended_precision,
            }

        # MoE router scale & redundancy priors
        r_xs = [
            float(r["depth_frac"])
            for r in router_points
            if r["depth_frac"] is not None
        ]
        r_log_norms = [
            float(r["log_row_norm_mean"])
            for r in router_points
            if r["depth_frac"] is not None
        ]
        r_cosines = [
            float(r["mean_abs_cosine"])
            for r in router_points
            if r["depth_frac"] is not None
        ]
        router_norm_fit = _fit_ols_line(r_xs, r_log_norms)
        router_cos_fit = _fit_ols_line(r_xs, r_cosines)

        per_model_router_priors: dict[str, Any] = {}
        for mid, rlist in sorted(router_by_model.items()):
            m_xs = [float(r["depth_frac"]) for r in rlist if r["depth_frac"] is not None]
            m_lns = [
                float(r["log_row_norm_mean"])
                for r in rlist
                if r["depth_frac"] is not None
            ]
            total_red = sum(int(r["redundant_expert_pairs"]) for r in rlist)
            per_model_router_priors[mid] = {
                "router_layers": len(rlist),
                "num_experts": rlist[0]["num_experts"],
                "row_norm_mean_median": round(
                    float(np.median([r["expert_row_norm_mean"] for r in rlist])), 6
                ),
                "d_log_router_norm_d_depth_frac": _fit_ols_line(m_xs, m_lns)["slope"],
                "mean_abs_cosine_median": round(
                    float(np.median([r["mean_abs_cosine"] for r in rlist])), 6
                ),
                "max_abs_cosine_max": round(
                    max(r["max_abs_cosine"] for r in rlist), 6
                ),
                "total_redundant_expert_pairs": total_red,
                "mean_redundancy_pair_rate": round(
                    float(np.mean([r["redundancy_pair_rate"] for r in rlist])), 6
                ),
            }

        moe_router_priors = {
            "total_router_layers_mined": len(router_points),
            "moe_models_mined": sorted(router_by_model.keys()),
            "d_log_router_norm_d_depth_frac": router_norm_fit["slope"],
            "router_norm_depth_fit": router_norm_fit,
            "router_cosine_depth_fit": router_cos_fit,
            "expert_row_norm_mean": _quantile_summary(
                [r["expert_row_norm_mean"] for r in router_points]
            ),
            "expert_row_norm_std": _quantile_summary(
                [r["expert_row_norm_std"] for r in router_points]
            ),
            "mean_abs_cosine": _quantile_summary(
                [r["mean_abs_cosine"] for r in router_points]
            ),
            "max_abs_cosine": _quantile_summary(
                [r["max_abs_cosine"] for r in router_points]
            ),
            "redundancy_pair_rate": _quantile_summary(
                [r["redundancy_pair_rate"] for r in router_points]
            ),
            "synthesize_router_contract": {
                "target_expert_row_norm": _quantile_summary(
                    [r["expert_row_norm_mean"] for r in router_points]
                )["median"]
                or 1.0,
                "max_expert_row_norm_cv": 0.25,
                "target_mean_abs_cosine_upper": 0.15,
                "fail_closed_redundant_pair_rate_upper": 0.02,
                "router_precision": "fp32_or_bf16_strict",
            },
            "per_model_router_priors": per_model_router_priors,
        }

        return {
            "schema": SCHEMA_EMPIRICAL_INIT_SCALING,
            "generated_at_et": et_now_iso(),
            "nas_profiles_dir": str(self.profiles_dir),
            "summary": {
                "models_profiled": len(per_model_summaries),
                "model_ids": [m["model_id"] for m in per_model_summaries],
                "subsystems_fitted": sorted(subsystem_laws.keys()),
                "total_matrices_mined": sum(len(v) for v in sub_points.values()),
                "total_moe_routers_mined": len(router_points),
            },
            "subsystem_scaling_laws": subsystem_laws,
            "moe_router_priors": moe_router_priors,
            "cere_math_synthesize_priors": {
                "schema": "cere.math.synthesize_init_priors/v1",
                "subsystems": synthesize_priors,
                "moe_router": moe_router_priors["synthesize_router_contract"],
            },
            "per_model_profiles": per_model_summaries,
        }


# ===========================================================================
# SIGNAL #4 — Hardware-Algorithm Kernel Co-Design Profiler
# ===========================================================================


MOTIF_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "motif_id": "kimi_delta_attention_kda",
        "title": "Kimi Delta Attention (KDA) Linear Recurrence",
        "anchor_descriptor": "qwen38-flash-next.json",
        "audit_capability_markers": [
            "kimi_delta_attention_kda",
            "linear_recurrent_attention",
        ],
        "kernel_family": "chunked_delta_rule_ssm",
        "base_citb_gap_proxy": 0.88,
        "decode_throughput_multiplier": 1.08,
        "l2_residency_affinity": "recurrent_state_sram_resident",
    },
    {
        "motif_id": "gdn_linear_recurrent_attention",
        "title": "Gated DeltaNet (GDN) Linear Recurrent Attention",
        "anchor_descriptor": "qwen38-flash-next.json",
        "audit_capability_markers": [
            "gdn_linear_recurrent_attention",
            "linear_recurrent_attention",
        ],
        "kernel_family": "fused_gated_delta_recurrence",
        "base_citb_gap_proxy": 0.91,
        "decode_throughput_multiplier": 1.00,
        "l2_residency_affinity": "state_matrix_l2_resident",
    },
    {
        "motif_id": "mxfp4_moe_blocks",
        "title": "MXFP4 Block-Scaled Sparse MoE Experts",
        "anchor_descriptor": "qwen38-flash-next.json",
        "audit_capability_markers": ["moe_experts_mxfp4"],
        "kernel_family": "grouped_gemm_mxfp4_e2m1",
        "base_citb_gap_proxy": 0.85,
        "decode_throughput_multiplier": 1.15,
        "l2_residency_affinity": "hot_expert_l2_pinning",
    },
    {
        "motif_id": "nvfp4_group16",
        "title": "NVFP4 Group-16 Dual-Scale Tensor Core GEMM",
        "anchor_descriptor": "inkling-2-mini.json",
        "audit_capability_markers": ["moe_experts_nvfp4"],
        "kernel_family": "sm120_nvfp4_group16_gemm",
        "base_citb_gap_proxy": 0.93,
        "decode_throughput_multiplier": 1.12,
        "l2_residency_affinity": "loop_core_fp4_l2_pinned",
    },
    {
        "motif_id": "attention_sinks",
        "title": "Learned Attention Sinks & Sink Projection",
        "anchor_descriptor": "inkling-2-mini.json",
        "audit_capability_markers": ["attention_sinks", "attention_sink_projection"],
        "kernel_family": "flash_decode_sink_augmented",
        "base_citb_gap_proxy": 0.84,
        "decode_throughput_multiplier": 0.99,
        "l2_residency_affinity": "sink_kv_l2_pinned",
    },
    {
        "motif_id": "dflash2_codebook_drafter",
        "title": "DFlash2 / DFlare Speculative Codebook Drafter",
        "anchor_descriptor": "inkling-2-mini.json",
        "audit_capability_markers": [
            "dflare_speculative_drafter",
            "mtp_speculative_drafter",
            "markov_rnn_speculative_head",
        ],
        "kernel_family": "speculative_tree_verify_fused",
        "base_citb_gap_proxy": 0.92,
        "decode_throughput_multiplier": 1.00,  # Uses live speculative_net_speedup
        "use_live_speculative_speedup": True,
        "l2_residency_affinity": "draft_head_l2_resident",
    },
    {
        "motif_id": "recurrent_loop_controllers",
        "title": "Recurrent Loop Controllers with Early-Exit Contraction",
        "anchor_descriptor": "inkling-2-mini.json",
        "audit_capability_markers": [
            "depth_residual_mixing",
            "attention_over_depth_residuals",
        ],
        "kernel_family": "loop_core_weight_reuse_graph",
        "base_citb_gap_proxy": 0.96,
        "decode_throughput_multiplier": 1.00,  # Uses live early_exit_potential_speedup
        "use_live_early_exit_speedup": True,
        "l2_residency_affinity": "loop_core_shared_l2_hit",
    },
    {
        "motif_id": "hyper_connections",
        "title": "Hyper-Connections Multi-Stream Depth Residual Mixing",
        "anchor_descriptor": "dice-8b.json",
        "audit_capability_markers": ["hyper_connections", "depth_residual_mixing"],
        "kernel_family": "fused_hyper_residual_stream",
        "base_citb_gap_proxy": 0.89,
        "decode_throughput_multiplier": 1.02,
        "l2_residency_affinity": "residual_stream_l2_resident",
    },
)


def _normalize_bottleneck(raw: str) -> str:
    low = str(raw).strip().lower()
    if "memory" in low or "bandwidth" in low:
        return "MemoryBandwidthBound"
    if "compute" in low:
        return "ComputeBound"
    if "launch" in low:
        return "LaunchOverheadBound"
    return raw or "Unknown"


def _compute_pareto_frontier_ids(
    items: Sequence[Mapping[str, Any]],
    *,
    x_key: str = "tok_s",
    y_key: str = "citb_gap_proxy",
    id_key: str = "entry_id",
) -> set[str]:
    """Return IDs on the 2D Pareto frontier maximizing ``(x_key, y_key)``."""
    pareto_ids: set[str] = set()
    for candidate in items:
        cx = float(candidate[x_key])
        cy = float(candidate[y_key])
        dominated = False
        for other in items:
            if other[id_key] == candidate[id_key]:
                continue
            ox = float(other[x_key])
            oy = float(other[y_key])
            if ox >= cx and oy >= cy and (ox > cx or oy > cy):
                dominated = True
                break
        if not dominated:
            pareto_ids.add(str(candidate[id_key]))
    return pareto_ids


class HardwareKernelCodesignProfiler:
    """Signal #4: Live ``cere-math physics`` roofline & 2026 motif Pareto profiler."""

    def __init__(
        self,
        *,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        descriptor_dir: Path = DEFAULT_MODEL_DESCRIPTOR_DIR,
        nas_dir: Path = DEFAULT_NAS_DIR,
        descriptors: Sequence[str] = DEFAULT_DESCRIPTORS,
        hw_profiles: Sequence[str] = DEFAULT_HW_PROFILES,
    ) -> None:
        self.cere_math_bin = Path(cere_math_bin)
        self.descriptor_dir = Path(descriptor_dir)
        self.nas_dir = Path(nas_dir)
        self.profiles_dir = self.nas_dir / "profiles"
        self.descriptors = tuple(descriptors)
        self.hw_profiles = tuple(hw_profiles)

    def _run_cere_math_physics(
        self, descriptor_path: Path, hw_profile: str
    ) -> dict[str, Any]:
        if not self.cere_math_bin.exists():
            raise FileNotFoundError(
                f"cere-math binary not found at {self.cere_math_bin}"
            )
        if not descriptor_path.exists():
            raise FileNotFoundError(
                f"model descriptor not found at {descriptor_path}"
            )
        proc = subprocess.run(
            [
                str(self.cere_math_bin),
                "physics",
                "--model",
                str(descriptor_path),
                "--hw",
                hw_profile,
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return json.loads(proc.stdout)

    def _discover_motif_nas_models(self) -> dict[str, list[str]]:
        """Map each 2026 motif to NAS models exhibiting it in ``*.audit.json``."""
        audit_caps: dict[str, set[str]] = {}
        if self.profiles_dir.exists():
            for audit_path in sorted(self.profiles_dir.glob("*.audit.json")):
                mid = _canonical_model_id(audit_path.name)
                data = json.loads(audit_path.read_text(encoding="utf-8"))
                caps = {str(c) for c in data.get("capabilities_unlocked", [])}
                profile = data.get("detected_profile", {})
                if profile.get("has_recurrent_loop_controllers"):
                    caps.add("recurrent_loop_controllers")
                audit_caps[mid] = caps

        motif_models: dict[str, list[str]] = {}
        for spec in MOTIF_CATALOG:
            markers = set(spec["audit_capability_markers"])
            matched = sorted(
                mid for mid, caps in audit_caps.items() if caps.intersection(markers)
            )
            motif_models[spec["motif_id"]] = matched
        return motif_models

    def harvest(self) -> dict[str, Any]:
        """Execute live ``cere-math physics`` and build motif Pareto rankings."""
        motif_nas_models = self._discover_motif_nas_models()
        physics_matrix: dict[tuple[str, str], dict[str, Any]] = {}
        model_hw_records: list[dict[str, Any]] = []

        for desc_name in self.descriptors:
            desc_path = self.descriptor_dir / desc_name
            for hw in self.hw_profiles:
                raw = self._run_cere_math_physics(desc_path, hw)
                rf = raw.get("roofline", {})
                qs = raw.get("quant_sensitivity", {})
                cg = raw.get("cuda_graph_safety", {})
                lm = raw.get("logit_margin_check", {})
                sp = raw.get("speculative_coupling", {})
                pc = raw.get("pass_convergence", {})

                regimes_by_label: dict[str, dict[str, Any]] = {}
                for reg in rf.get("regimes", []):
                    label = str(reg.get("regime_label", "unknown"))
                    regimes_by_label[label] = {
                        "regime_label": label,
                        "estimated_tok_per_sec": round(
                            _safe_float(reg.get("estimated_tok_per_sec")), 4
                        ),
                        "estimated_step_ms": round(
                            _safe_float(reg.get("estimated_step_ms")), 4
                        ),
                        "bottleneck": _normalize_bottleneck(
                            str(reg.get("bottleneck", ""))
                        ),
                        "raw_bottleneck": str(reg.get("bottleneck", "")),
                        "arithmetic_intensity_flop_per_byte": round(
                            _safe_float(reg.get("arithmetic_intensity_flop_per_byte")),
                            4,
                        ),
                        "hardware_ridge_point_flop_per_byte": round(
                            _safe_float(reg.get("hardware_ridge_point_flop_per_byte")),
                            4,
                        ),
                        "l2_weight_residency_hit_rate": round(
                            _safe_float(reg.get("l2_weight_residency_hit_rate")), 6
                        ),
                        "loop_core_shared_l2_hit_rate": round(
                            _safe_float(reg.get("loop_core_shared_l2_hit_rate")), 6
                        ),
                    }

                decode_c1 = regimes_by_label.get("decode_c1", {})
                prefill = regimes_by_label.get("prefill_4096", {})
                num_phys = max(1, int(qs.get("num_physical_layers", 1) or 1))
                nvfp4_safe_ratio = len(qs.get("nvfp4_safe_physical_layers", [])) / float(
                    num_phys
                )

                record = {
                    "descriptor": desc_name,
                    "model_id": str(raw.get("model_id", _canonical_model_id(desc_name))),
                    "model_type": str(raw.get("model_type", "unknown")),
                    "source_graph_id": str(raw.get("source_graph_id", "")),
                    "hardware_profile": hw,
                    "hardware_specs": {
                        "hbm_bandwidth_gb_s": _safe_float(
                            rf.get("hardware", {}).get("hbm_bandwidth_gb_s")
                        ),
                        "l2_cache_bytes": int(
                            rf.get("hardware", {}).get("l2_cache_bytes", 0) or 0
                        ),
                        "peak_fp4_tflops": _safe_float(
                            rf.get("hardware", {}).get("peak_fp4_tflops")
                        ),
                        "supports_fp4_tensor_core": bool(
                            rf.get("hardware", {}).get("supports_fp4_tensor_core", False)
                        ),
                        "supports_cuda_graphs": bool(
                            rf.get("hardware", {}).get("supports_cuda_graphs", False)
                        ),
                    },
                    "fits_in_vram": bool(rf.get("fits_in_vram", False)),
                    "cuda_graph_safe": bool(
                        cg.get("cuda_graph_safe", rf.get("cuda_graph_safe", False))
                    ),
                    "loop_passes": int(rf.get("loop_passes", 1) or 1),
                    "loop_core_shared_weight_bytes": int(
                        rf.get("loop_core_shared_weight_bytes", 0) or 0
                    ),
                    "decode_c1_tok_s": decode_c1.get("estimated_tok_per_sec", 0.0),
                    "decode_c1_bottleneck": decode_c1.get("bottleneck", "Unknown"),
                    "prefill_4096_tok_s": prefill.get("estimated_tok_per_sec", 0.0),
                    "prefill_4096_bottleneck": prefill.get("bottleneck", "Unknown"),
                    "l2_loop_core_residency": {
                        "loop_core_shared_l2_hit_rate": decode_c1.get(
                            "loop_core_shared_l2_hit_rate", 0.0
                        ),
                        "l2_weight_residency_hit_rate": decode_c1.get(
                            "l2_weight_residency_hit_rate", 0.0
                        ),
                        "loop_core_shared_weight_bytes": int(
                            rf.get("loop_core_shared_weight_bytes", 0) or 0
                        ),
                    },
                    "quant_safety": {
                        "nvfp4_safe_layer_ratio": round(nvfp4_safe_ratio, 4),
                        "projected_final_logit_perturbation": round(
                            _safe_float(qs.get("projected_final_logit_perturbation")), 6
                        ),
                        "top1_flip_impossible": bool(
                            lm.get("top1_flip_impossible", False)
                        ),
                    },
                    "speculative_optimal_k": int(sp.get("optimal_k", 0) or 0),
                    "speculative_net_speedup": round(
                        _safe_float(sp.get("optimal_net_speedup"), 1.0), 4
                    ),
                    "early_exit_safe_at_pass": pc.get("early_exit_safe_at_pass"),
                    "early_exit_potential_speedup": round(
                        _safe_float(pc.get("potential_speedup_from_early_exit"), 1.0), 4
                    ),
                    "regimes": regimes_by_label,
                }
                physics_matrix[(desc_name, hw)] = record
                model_hw_records.append(record)

        # Pair all 8 2026 NAS motifs with live roofline telemetry & compute Pareto frontier
        motif_evaluations: list[dict[str, Any]] = []
        by_hw: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for spec in MOTIF_CATALOG:
            anchor_desc = spec["anchor_descriptor"]
            for hw in self.hw_profiles:
                phys = physics_matrix[(anchor_desc, hw)]
                base_tok_s = float(phys["decode_c1_tok_s"])

                # Apply hardware-aware throughput factor grounded in live cere-math outputs
                if spec.get("use_live_speculative_speedup"):
                    effective_mult = float(phys["speculative_net_speedup"])
                elif spec.get("use_live_early_exit_speedup"):
                    effective_mult = float(phys["early_exit_potential_speedup"])
                else:
                    effective_mult = float(spec["decode_throughput_multiplier"])
                    # FP4 motifs get full multiplier only when FP4 tensor cores are supported
                    if (
                        spec["motif_id"] in ("nvfp4_group16", "mxfp4_moe_blocks")
                        and not phys["hardware_specs"]["supports_fp4_tensor_core"]
                    ):
                        effective_mult = round(effective_mult * 0.88, 4)

                tok_s = round(base_tok_s * effective_mult, 4)

                # Deterministic CITB gap proxy combining motif capability + live quant safety
                quant_bonus = 0.04 * float(phys["quant_safety"]["nvfp4_safe_layer_ratio"])
                margin_bonus = 0.02 if phys["quant_safety"]["top1_flip_impossible"] else 0.0
                citb_gap_proxy = round(
                    min(1.0, float(spec["base_citb_gap_proxy"]) + quant_bonus + margin_bonus),
                    6,
                )
                effective_intel_per_sec = round(tok_s * citb_gap_proxy, 4)

                entry_id = f"{spec['motif_id']}@{hw}"
                entry = {
                    "entry_id": entry_id,
                    "motif_id": spec["motif_id"],
                    "title": spec["title"],
                    "kernel_family": spec["kernel_family"],
                    "hardware_profile": hw,
                    "anchor_descriptor": anchor_desc,
                    "anchor_model_id": phys["model_id"],
                    "nas_models_exhibiting_motif": motif_nas_models.get(
                        spec["motif_id"], []
                    ),
                    "decode_bottleneck": phys["decode_c1_bottleneck"],
                    "prefill_bottleneck": phys["prefill_4096_bottleneck"],
                    "l2_loop_core_residency": {
                        **phys["l2_loop_core_residency"],
                        "affinity_strategy": spec["l2_residency_affinity"],
                    },
                    "cuda_graph_safe": phys["cuda_graph_safe"],
                    "fits_in_vram": phys["fits_in_vram"],
                    "base_decode_tok_s": base_tok_s,
                    "throughput_multiplier": round(effective_mult, 4),
                    "tok_s": tok_s,
                    "citb_gap_proxy": citb_gap_proxy,
                    "effective_intelligence_per_sec": effective_intel_per_sec,
                }
                motif_evaluations.append(entry)
                by_hw[hw].append(entry)

        # Compute per-hardware Pareto frontiers & rankings
        pareto_by_hardware: dict[str, list[dict[str, Any]]] = {}
        for hw in self.hw_profiles:
            hw_entries = sorted(
                by_hw[hw],
                key=lambda e: (-e["effective_intelligence_per_sec"], e["motif_id"]),
            )
            frontier_ids = _compute_pareto_frontier_ids(hw_entries)
            for rank_idx, item in enumerate(hw_entries, start=1):
                item["hw_pareto_rank"] = rank_idx
                item["hw_pareto_optimal"] = item["entry_id"] in frontier_ids
            pareto_by_hardware[hw] = hw_entries

        # Compute global Pareto frontier & ranking across all (motif, hardware) pairs
        global_ranked = sorted(
            motif_evaluations,
            key=lambda e: (-e["effective_intelligence_per_sec"], e["entry_id"]),
        )
        global_frontier_ids = _compute_pareto_frontier_ids(global_ranked)
        for rank_idx, item in enumerate(global_ranked, start=1):
            item["global_pareto_rank"] = rank_idx
            item["global_pareto_optimal"] = item["entry_id"] in global_frontier_ids

        return {
            "schema": SCHEMA_HARDWARE_KERNEL_CODESIGN,
            "generated_at_et": et_now_iso(),
            "cere_math_binary": str(self.cere_math_bin),
            "descriptor_dir": str(self.descriptor_dir),
            "summary": {
                "descriptors_profiled": list(self.descriptors),
                "hardware_profiles": list(self.hw_profiles),
                "live_physics_runs": len(model_hw_records),
                "motifs_evaluated": len(MOTIF_CATALOG),
                "motif_hardware_pairs": len(global_ranked),
                "global_pareto_frontier_size": len(global_frontier_ids),
                "top_motif_hardware_pair": {
                    "entry_id": global_ranked[0]["entry_id"],
                    "motif_id": global_ranked[0]["motif_id"],
                    "hardware_profile": global_ranked[0]["hardware_profile"],
                    "tok_s": global_ranked[0]["tok_s"],
                    "citb_gap_proxy": global_ranked[0]["citb_gap_proxy"],
                    "effective_intelligence_per_sec": global_ranked[0][
                        "effective_intelligence_per_sec"
                    ],
                }
                if global_ranked
                else None,
            },
            "live_physics_matrix": model_hw_records,
            "pareto_by_hardware": pareto_by_hardware,
            "global_pareto_ranking": global_ranked,
        }


# ===========================================================================
# Consolidated Markdown Report (Eastern Time only) & Unified Runner
# ===========================================================================


def render_fourth_wave_report_md(
    *,
    signal1: Mapping[str, Any],
    signal2: Mapping[str, Any],
    signal3: Mapping[str, Any],
    signal4: Mapping[str, Any],
    generated_at_human_et: str,
) -> str:
    """Render consolidated Fourth-Wave Frontier Markdown report strictly in ET."""
    s1 = signal1["summary"]
    s2 = signal2["summary"]
    s3 = signal3["summary"]
    s4 = signal4["summary"]

    lines: list[str] = [
        "# CERE Fourth-Wave Frontier Harvester Report",
        "",
        f"- **Generated (ET):** {generated_at_human_et}",
        "- **Timezone Policy:** America/New_York (Eastern Time)",
        "- **Signals Harvested:** #1 Multimodal Code Grounding, #2 Multi-Agent Protocols, "
        "#3 Empirical Init & Depth-Scaling Laws, #4 Hardware-Algorithm Kernel Co-Design",
        "",
        "---",
        "",
        "## Signal #1 — Multimodal Vision/Audio to Code Grounding",
        "",
        f"- **Models Scanned:** {s1['models_scanned']}",
        f"- **Multimodal Models Found:** {s1['multimodal_models']}",
        f"- **Vision-Enabled Models ({len(s1['vision_enabled_models'])}):** "
        f"{', '.join(s1['vision_enabled_models']) or 'none'}",
        f"- **Audio-Enabled Models ({len(s1['audio_enabled_models'])}):** "
        f"{', '.join(s1['audio_enabled_models']) or 'none'}",
        f"- **Total Vision Encoder Footprint:** {s1['total_vision_encoder_mib']:.3f} MiB",
        f"- **Total Audio Encoder Footprint:** {s1['total_audio_encoder_mib']:.3f} MiB",
        f"- **Projector Alignment Contract:** `max_norm_ratio_drift <= "
        f"{signal1['projector_alignment_invariants']['max_norm_ratio_drift']}`, "
        f"`max_subspace_drift <= {signal1['projector_alignment_invariants']['max_subspace_drift']}`, "
        f"`vision_weights_frozen = {signal1['projector_alignment_invariants']['vision_weights_frozen']}`",
        "",
        "| Model | Modalities | Vision Tensors / MiB | Audio Tensors / MiB | Capabilities |",
        "| --- | --- | --- | --- | --- |",
    ]

    for row in signal1["model_inventory"]:
        if not (row["has_vision_encoder"] or row["has_audio_encoder"]):
            continue
        vis = row["vision_encoder"]
        aud = row["audio_encoder"]
        vis_str = f"{vis['tensor_count']} / {vis['total_mib']:.1f}" if vis else "—"
        aud_str = f"{aud['tensor_count']} / {aud['total_mib']:.1f}" if aud else "—"
        caps = ", ".join(row["multimodal_capabilities"]) or "—"
        lines.append(
            f"| `{row['model_id']}` | {', '.join(row['modalities'])} | "
            f"{vis_str} | {aud_str} | {caps} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Signal #2 — Multi-Agent Delegation & Conflict-Resolution Protocols",
            "",
            f"- **Verified Templates:** {s2['verified_template_count']} "
            f"(all formally verified: `{s2['all_templates_formally_verified']}`)",
            f"- **Conflict-Recovery FSM:** {s2['fsm_state_count']} states, "
            f"{s2['fsm_transition_count']} transitions",
            "- **Formal Checks Enforced:** strict pairwise write-set disjointness, "
            "Kahn's-algorithm DAG acyclicity, worktree isolation compliance, atomic merge ordering.",
            "",
            "| Template | Workers | Disjoint | Acyclic | Isolated | Waves |",
            "| --- | ---: | :---: | :---: | :---: | ---: |",
        ]
    )

    for tpl in signal2["delegation_templates"]:
        fv = tpl["formal_verification"]
        lines.append(
            f"| `{tpl['template_id']}` | {fv['worker_count']} | "
            f"{fv['write_set_disjoint']} | {fv['dag_acyclic']} | "
            f"{fv['worktree_isolation_compliant']} | {len(fv['execution_waves'])} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Signal #3 — Empirical Initialization & Depth-Scaling Laws",
            "",
            f"- **Static Profiles Mined:** {s3['models_profiled']} "
            f"({', '.join(s3['model_ids'])})",
            f"- **Matrices Mined:** {s3['total_matrices_mined']}",
            f"- **MoE Routers Mined:** {s3['total_moe_routers_mined']}",
            f"- **MoE Router Depth Slope `d(log_router_norm)/d(depth_frac)`:** "
            f"`{signal3['moe_router_priors']['d_log_router_norm_d_depth_frac']:+.6f}`",
            "",
            "| Subsystem | Samples | `d(log_norm)/d(depth_frac)` | `d(stable_rank)/d(depth_frac)` | 6-Sigma Upper Bound | Precision Floor |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    priors_map = signal3["cere_math_synthesize_priors"]["subsystems"]
    for sub_name, law in sorted(signal3["subsystem_scaling_laws"].items()):
        pr = priors_map[sub_name]
        lines.append(
            f"| `{sub_name}` | {law['sample_count']} | "
            f"`{law['d_log_norm_d_depth_frac']:+.6f}` | "
            f"`{law['stable_rank_trajectory']['d_stable_rank_d_depth_frac']:+.4f}` | "
            f"`{law['outlier_6sigma_bounds']['fail_closed_upper_bound']:.6f}` | "
            f"`{pr['recommended_precision_floor']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Signal #4 — Hardware-Algorithm Kernel Co-Design & Pareto Frontier",
            "",
            f"- **Live `cere-math physics` Runs:** {s4['live_physics_runs']} "
            f"({len(s4['descriptors_profiled'])} models x {len(s4['hardware_profiles'])} hardware targets)",
            f"- **2026 Architectural Motifs Evaluated:** {s4['motifs_evaluated']}",
            f"- **Global Pareto Frontier Size:** {s4['global_pareto_frontier_size']}",
            "",
            "### Top Hardware-Motif Pareto Rankings (`effective_intelligence_per_sec = tok_s * citb_gap_proxy`)",
            "",
            "| Global Rank | Motif | Hardware | Decode Bottleneck | Prefill Bottleneck | CUDA Graph Safe | `tok/s` | `citb_gap_proxy` | `effective_intel/s` | Pareto |",
            "| ---: | --- | --- | --- | --- | :---: | ---: | ---: | ---: | :---: |",
        ]
    )

    for item in signal4["global_pareto_ranking"][:12]:
        lines.append(
            f"| {item['global_pareto_rank']} | `{item['motif_id']}` | "
            f"`{item['hardware_profile']}` | `{item['decode_bottleneck']}` | "
            f"`{item['prefill_bottleneck']}` | `{item['cuda_graph_safe']}` | "
            f"{item['tok_s']:.2f} | {item['citb_gap_proxy']:.4f} | "
            f"**{item['effective_intelligence_per_sec']:.2f}** | "
            f"{'YES' if item['global_pareto_optimal'] else 'no'} |"
        )

    lines.append("")
    report = "\n".join(lines)
    # Fail-closed Eastern Time guard: never emit UTC strings in markdown reports.
    assert "UTC" not in report, "Markdown report must strictly use Eastern Time (ET), never UTC"
    return report


def run_fourth_wave_harvest(
    *,
    out_dir: Path,
    nas_dir: Path = DEFAULT_NAS_DIR,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    descriptor_dir: Path = DEFAULT_MODEL_DESCRIPTOR_DIR,
    descriptors: Sequence[str] = DEFAULT_DESCRIPTORS,
    hw_profiles: Sequence[str] = DEFAULT_HW_PROFILES,
) -> dict[str, Any]:
    """Run all 4 Fourth-Wave Frontier harvesters and emit artifacts + manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    signal1 = MultimodalCodeGroundingHarvester(nas_dir=nas_dir).harvest()
    signal2 = MultiAgentProtocolHarvester().harvest()
    signal3 = EmpiricalInitScalingMiner(nas_dir=nas_dir).harvest()
    signal4 = HardwareKernelCodesignProfiler(
        cere_math_bin=cere_math_bin,
        descriptor_dir=descriptor_dir,
        nas_dir=nas_dir,
        descriptors=descriptors,
        hw_profiles=hw_profiles,
    ).harvest()

    generated_human_et = et_now_human()
    report_md = render_fourth_wave_report_md(
        signal1=signal1,
        signal2=signal2,
        signal3=signal3,
        signal4=signal4,
        generated_at_human_et=generated_human_et,
    )

    artifact_map: dict[str, Path] = {
        "multimodal_code_grounding.json": atomic_write_json(
            out_path / "multimodal_code_grounding.json", signal1
        ),
        "multi_agent_protocols.json": atomic_write_json(
            out_path / "multi_agent_protocols.json", signal2
        ),
        "empirical_init_scaling_laws.json": atomic_write_json(
            out_path / "empirical_init_scaling_laws.json", signal3
        ),
        "hardware_kernel_codesign.json": atomic_write_json(
            out_path / "hardware_kernel_codesign.json", signal4
        ),
        "FOURTH_WAVE_FRONTIER_REPORT.md": atomic_write_text(
            out_path / "FOURTH_WAVE_FRONTIER_REPORT.md", report_md
        ),
    }

    manifest_artifacts: dict[str, dict[str, Any]] = {}
    for filename, fpath in artifact_map.items():
        manifest_artifacts[filename] = {
            "path": str(fpath),
            "sha256": sha256_file(fpath),
            "size_bytes": fpath.stat().st_size,
        }

    manifest = {
        "schema": SCHEMA_FOURTH_WAVE_MANIFEST,
        "generated_at_et": et_now_iso(),
        "generated_at_human_et": generated_human_et,
        "out_dir": str(out_path),
        "nas_dir": str(nas_dir),
        "status": "completed",
        "artifacts": manifest_artifacts,
        "signals_summary": {
            "signal_1_multimodal": signal1["summary"],
            "signal_2_multi_agent": signal2["summary"],
            "signal_3_init_scaling": signal3["summary"],
            "signal_4_hw_codesign": signal4["summary"],
        },
    }
    manifest_path = atomic_write_json(out_path / "fourth_wave_manifest.json", manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CERE Fourth-Wave Frontier Harvester (Signals #1–#4)"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for JSON artifacts, report, and manifest.",
    )
    parser.add_argument(
        "--nas-dir",
        type=Path,
        default=DEFAULT_NAS_DIR,
        help="Read-only NAS research root containing profiles/*.json.",
    )
    parser.add_argument(
        "--cere-math-bin",
        type=Path,
        default=DEFAULT_CERE_MATH_BIN,
        help="Path to compiled cere-math binary.",
    )
    parser.add_argument(
        "--descriptor-dir",
        type=Path,
        default=DEFAULT_MODEL_DESCRIPTOR_DIR,
        help="Directory containing shipped model descriptor JSON files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit manifest JSON summary to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = run_fourth_wave_harvest(
        out_dir=args.out_dir,
        nas_dir=args.nas_dir,
        cere_math_bin=args.cere_math_bin,
        descriptor_dir=args.descriptor_dir,
    )
    if args.emit_json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(
            f"Fourth-Wave Frontier harvest complete ({manifest['generated_at_human_et']}): "
            f"{len(manifest['artifacts'])} artifacts written to {manifest['out_dir']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
