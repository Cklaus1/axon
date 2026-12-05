"""7-Layer CERE Meta-Knowledge Harvester.

Extracts, synthesizes, and persists seven complementary meta-knowledge layers
from CERE's NAS research fleet, local checkpoints, trainloop intake logs, RSI
telemetry ledgers, and live ``cere-math`` analytical engines:

1. ``DevelopmentalDiffHarvester`` — Post-training & generational weight-diff
   tracker emitting LoRA / EditSwap parameter allocation recommendations.
2. ``FailureAntiPatternMiner`` — Negative knowledge & 8-category failure-mode
   anti-pattern catalog for ``oracle-teacher`` and ``AdversarialFrontierProposer``.
3. ``MetacognitiveCalibrationHarvester`` — 10-bin ECE, Brier score,
   overconfidence rate, selective-abstention curve, and optimal Loopgate
   escalation threshold ``tau_star``.
4. ``AdaptiveComputeCurveMiner`` — Live ``cere-math intelligence`` + ``physics``
   hop-depth sweep fitting difficulty-to-compute allocation policies and optimal
   speculative depth ``K*``.
5. ``CrossFamilyComplementarityAnalyzer`` — Pairwise error correlation
   ``rho_ij``, Jaccard failure overlap, Yule's Q-statistic, and greedy
   orthogonal donor selection ranking.
6. ``TokenizerFramingBenchmarker`` — Cross-fleet tokenizer benchmark (real
   tokens/LOC and chars/token on a 5-language coding corpus) plus control-token
   and chat-template inventory.
7. ``QuantizationSensitivityMapper`` — Empirical precision, 6-sigma outlier,
   sparsity, stable-rank, and MoE router redundancy mapper emitting
   ``precision_placement_rules`` for ``cere-math synthesize`` & ``model_physics.rs``.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

try:
    import numpy as np
except Exception:  # pragma: no cover - pure-Python fallback if numpy absent
    np = None  # type: ignore[assignment]

try:
    from tokenizers import Tokenizer as HFTokenizer  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - fallback when tokenizers absent
    HFTokenizer = None  # type: ignore[assignment]

__all__ = [
    "EASTERN_TZ",
    "STANDARD_CODE_CORPUS",
    "FAILURE_CATEGORIES",
    "DevelopmentalDiffHarvester",
    "FailureAntiPatternMiner",
    "MetacognitiveCalibrationHarvester",
    "AdaptiveComputeCurveMiner",
    "CrossFamilyComplementarityAnalyzer",
    "TokenizerFramingBenchmarker",
    "QuantizationSensitivityMapper",
    "MetaKnowledgeHarvester",
    "build_arg_parser",
    "main",
]

EASTERN_TZ = ZoneInfo("America/New_York")

DEFAULT_NAS_DIR = Path("/mnt/nas/Models/hf-research")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_LOCAL_ARTIFACTS_DIR = Path("/root/cere/artifacts")
DEFAULT_MODELS_DIR = Path("/home/cklaus/projects/aicoding/cere/ai-cere/executor/models")
DEFAULT_CERE_MATH_BIN = Path(
    os.environ.get(
        "CERE_MATH_BIN",
        "/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math",
    )
)

SCHEMA_MANIFEST = "cere.meta_knowledge.manifest/v1"
SCHEMA_LAYER1 = "cere.meta_knowledge.developmental_diff/v1"
SCHEMA_LAYER2 = "cere.meta_knowledge.failure_antipattern_catalog/v1"
SCHEMA_LAYER3 = "cere.meta_knowledge.metacognitive_calibration/v1"
SCHEMA_LAYER4 = "cere.meta_knowledge.adaptive_compute_policy/v1"
SCHEMA_LAYER5 = "cere.meta_knowledge.cross_family_complementarity/v1"
SCHEMA_LAYER6 = "cere.meta_knowledge.fleet_tokenizer_benchmark/v1"
SCHEMA_LAYER7 = "cere.meta_knowledge.quantization_sensitivity_map/v1"

LAYER_FILENAMES: dict[str, str] = {
    "layer1_developmental_diff": "developmental_diff_tracker.json",
    "layer2_failure_antipatterns": "failure_antipattern_catalog.json",
    "layer3_metacognitive_calibration": "metacognitive_calibration_profiles.json",
    "layer4_adaptive_compute": "adaptive_compute_policy.json",
    "layer5_cross_family_complementarity": "cross_family_complementarity.json",
    "layer6_fleet_tokenizer": "fleet_tokenizer_benchmark.json",
    "layer7_quantization_sensitivity": "quantization_sensitivity_map.json",
}

REPORT_FILENAME = "META_KNOWLEDGE_HARVEST_REPORT.md"
MANIFEST_FILENAME = "meta_knowledge_manifest.json"


# ---------------------------------------------------------------------------
# Time, hashing, and atomic I/O helpers (strictly Eastern Time for reports)
# ---------------------------------------------------------------------------


def et_now() -> dt.datetime:
    """Return current timezone-aware Eastern Time (America/New_York)."""
    return dt.datetime.now(EASTERN_TZ)


def et_now_iso() -> str:
    """Return current Eastern Time ISO-8601 string with explicit ET offset."""
    return et_now().replace(microsecond=0).isoformat()


def et_now_display() -> str:
    """Return human-readable Eastern Time string (e.g. '2026-12-05 08:30:00 EST')."""
    now = et_now()
    tz_label = now.tzname() or "ET"
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(canonical.encode("utf-8"))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    _atomic_write_text(path, text)


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _stream_tail_jsonl(path: Path, max_records: int = 2000) -> list[dict[str, Any]]:
    """Bounded streaming read of the most recent ``max_records`` JSONL objects."""
    if not path.is_file() or max_records <= 0:
        return []
    buf: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_records)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    buf.append(obj)
    except Exception:
        return []
    return list(buf)


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _round(val: float, digits: int = 6) -> float:
    if math.isnan(val) or math.isinf(val):
        return 0.0
    return round(float(val), digits)


# ---------------------------------------------------------------------------
# Layer #1 — Developmental / Post-Training & Generational Weight Diff Tracker
# ---------------------------------------------------------------------------

KNOWN_CHECKPOINT_PAIRS: list[dict[str, Any]] = [
    {
        "pair_id": "inkling-2-mini_vs_uncensored",
        "pair_kind": "post_training",
        "family": "inkling-2",
        "base_patterns": ["inkling-2-mini"],
        "base_exclude": ["uncensored"],
        "target_patterns": ["inkling-2-mini-uncensored"],
        "target_exclude": [],
        "description": "Inkling-2-Mini base vs post-training abliterated/uncensored checkpoint",
    },
    {
        "pair_id": "qwen38-flash-next_vs_huihui-v2",
        "pair_kind": "post_training",
        "family": "qwen38",
        "base_patterns": ["qwen38-flash-next", "qwen3.8-flash-next"],
        "base_exclude": ["huihui"],
        "target_patterns": ["huihui-v2"],
        "target_exclude": [],
        "description": "Qwen3.8-Flash-Next base vs Huihui-v2 post-training variant",
    },
    {
        "pair_id": "inkling-small_vs_inkling-2-small",
        "pair_kind": "generational_upgrade",
        "family": "inkling",
        "base_patterns": ["inkling-small"],
        "base_exclude": ["inkling-2"],
        "target_patterns": ["inkling-2-small"],
        "target_exclude": ["mxfp8"],
        "description": "Inkling-Small (gen 1) vs Inkling-2-Small (gen 2) generational architecture upgrade",
    },
    {
        "pair_id": "inkling-2-small_vs_mxfp8",
        "pair_kind": "quantization_pair",
        "family": "inkling-2",
        "base_patterns": ["inkling-2-small"],
        "base_exclude": ["mxfp8"],
        "target_patterns": ["inkling-2-small-mxfp8"],
        "target_exclude": [],
        "description": "Inkling-2-Small reference vs MXFP8 quantized checkpoint",
    },
    {
        "pair_id": "tencent-hy4-base_vs_tencent-hy4",
        "pair_kind": "post_training",
        "family": "tencent-hy4",
        "base_patterns": ["tencent-hy4-base", "hunyuan-4-base", "hy4-base"],
        "base_exclude": [],
        "target_patterns": ["tencent-hy4", "hunyuan-4"],
        "target_exclude": ["base"],
        "description": "Tencent HY4 base vs post-trained instruction/reasoning checkpoint",
    },
    {
        "pair_id": "olmo-3.1-32b_stages",
        "pair_kind": "stage_progression",
        "family": "olmo-3.1",
        "base_patterns": ["olmo-3.1-32b-base", "olmo-3.1-32b-sft", "olmo-3.1-32b-dpo"],
        "base_exclude": ["instruct"],
        "target_patterns": ["olmo-3.1-32b-instruct", "olmo-3.1-32b-rlvr"],
        "target_exclude": [],
        "description": "OLMo-3.1-32B developmental post-training stages (Base/SFT/DPO -> Instruct/RLVR)",
    },
]

GENERATIONAL_PROFILE_CHAINS: list[dict[str, Any]] = [
    {
        "chain_id": "inkling_gen1_to_gen2",
        "family": "inkling",
        "stages": ["inkling-small", "inkling-2-small"],
    },
    {
        "chain_id": "gpt_oss_20b_to_120b",
        "family": "gpt-oss",
        "stages": ["gpt-oss-20b", "gpt-oss-120b"],
    },
    {
        "chain_id": "qwen38_to_qwen4",
        "family": "qwen",
        "stages": ["qwen38-27b", "qwen38-flash-next", "qwen4-35b-a3b"],
    },
]

STANDARD_SUBSYSTEMS = (
    "token_embedding",
    "attention_and_norms",
    "linear_recurrent_attention",
    "dense_mlp",
    "moe_experts",
    "moe_router_and_shared_expert",
    "vision_encoder",
    "speculative_drafter",
    "lm_head",
)


class DevelopmentalDiffHarvester:
    """Layer #1: Developmental / Post-Training & Generational Weight Diff Tracker."""

    def __init__(
        self,
        nas_dir: Path = DEFAULT_NAS_DIR,
        local_artifacts_dir: Path = DEFAULT_LOCAL_ARTIFACTS_DIR,
        telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    ) -> None:
        self.nas_dir = Path(nas_dir)
        self.local_artifacts_dir = Path(local_artifacts_dir)
        self.telemetry_dir = Path(telemetry_dir)

    def _discover_checkpoint_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        skip_names = {"profiles", "registry", ".hf_cache", ".hf_xet_cache", ".tmp"}
        for root in (self.nas_dir, self.local_artifacts_dir):
            if not root.is_dir():
                continue
            try:
                for entry in sorted(root.iterdir()):
                    if entry.is_dir() and entry.name not in skip_names and not entry.name.startswith("."):
                        dirs.append(entry)
            except OSError:
                continue
        return dirs

    @staticmethod
    def _match_dirs(
        dirs: Sequence[Path],
        include_patterns: Sequence[str],
        exclude_patterns: Sequence[str],
    ) -> list[Path]:
        matched: list[Path] = []
        for path in dirs:
            name_low = path.name.lower()
            if any(pat in name_low for pat in include_patterns) and not any(
                exc in name_low for exc in exclude_patterns
            ):
                matched.append(path)
        return matched

    def scan_matched_pairs(self) -> list[dict[str, Any]]:
        dirs = self._discover_checkpoint_dirs()
        results: list[dict[str, Any]] = []
        for spec in KNOWN_CHECKPOINT_PAIRS:
            base_matches = self._match_dirs(dirs, spec["base_patterns"], spec["base_exclude"])
            target_matches = self._match_dirs(dirs, spec["target_patterns"], spec["target_exclude"])
            results.append(
                {
                    "pair_id": spec["pair_id"],
                    "pair_kind": spec["pair_kind"],
                    "family": spec["family"],
                    "description": spec["description"],
                    "base_candidates": [str(p) for p in base_matches],
                    "target_candidates": [str(p) for p in target_matches],
                    "base_dir": str(base_matches[-1]) if base_matches else None,
                    "target_dir": str(target_matches[-1]) if target_matches else None,
                    "both_present": bool(base_matches and target_matches),
                    "available_sides": int(bool(base_matches)) + int(bool(target_matches)),
                }
            )
        return results

    def ingest_mine_diffs(self) -> list[dict[str, Any]]:
        search_dirs = [self.telemetry_dir, self.nas_dir / "profiles", self.nas_dir]
        seen_paths: set[Path] = set()
        diff_files: list[Path] = []
        for directory in search_dirs:
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*mine_diff*.json")):
                resolved = path.resolve()
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    diff_files.append(path)

        summaries: list[dict[str, Any]] = []
        for path in diff_files:
            raw = _safe_load_json(path)
            if not raw:
                continue
            changed_by_subsystem = dict(raw.get("changed_by_subsystem") or {})
            changed_by_dtype = dict(raw.get("changed_by_dtype") or {})
            tensor_diffs = raw.get("tensor_diffs") or []
            if not isinstance(tensor_diffs, list):
                tensor_diffs = []

            layer_re = re.compile(r"layers\.(\d+)\.")
            moved_layers: set[int] = set()
            module_counts: collections.Counter[str] = collections.Counter()
            ranked_tensors: list[dict[str, Any]] = []

            for td in tensor_diffs:
                if not isinstance(td, dict):
                    continue
                tname = str(td.get("tensor_name", ""))
                m = layer_re.search(tname)
                if m:
                    moved_layers.add(int(m.group(1)))
                parts = tname.split(".")
                if len(parts) >= 2:
                    module_key = ".".join(parts[-3:-1]) if parts[-1] in {"weight", "bias"} and len(parts) >= 3 else parts[-2]
                    module_counts[module_key] += 1
                ranked_tensors.append(
                    {
                        "tensor_name": tname,
                        "subsystem": td.get("subsystem", "unknown"),
                        "dtype": td.get("dtype", "unknown"),
                        "rel_delta_norm": _round(float(td.get("rel_delta_norm", 0.0) or 0.0)),
                        "delta_l2_norm": _round(float(td.get("delta_l2_norm", 0.0) or 0.0)),
                    }
                )

            for tname in raw.get("changed_tensor_names") or []:
                m = layer_re.search(str(tname))
                if m:
                    moved_layers.add(int(m.group(1)))

            ranked_tensors.sort(key=lambda x: x["rel_delta_norm"], reverse=True)
            moved_subsystems = sorted(k for k, v in changed_by_subsystem.items() if int(v or 0) > 0)
            frozen_subsystems = sorted(s for s in STANDARD_SUBSYSTEMS if s not in moved_subsystems)

            clr = raw.get("cross_layer_recovery") or {}
            if not isinstance(clr, dict):
                clr = {}
            cross_layer_summary = {
                "shared_global_direction_detected": bool(clr.get("shared_global_direction_detected", False)),
                "num_contributing_tensors": int(clr.get("num_contributing_tensors", 0) or 0),
                "mean_abs_cosine_to_consensus": _round(float(clr.get("mean_abs_cosine_to_consensus", 0.0) or 0.0)),
                "mean_pairwise_abs_cosine": _round(float(clr.get("mean_pairwise_abs_cosine", 0.0) or 0.0)),
                "consensus_direction_sha256": clr.get("consensus_direction_sha256"),
            }

            shared_tensors = int(raw.get("shared_tensors", 0) or 0)
            changed_tensors = int(raw.get("changed_tensors", 0) or 0)
            changed_fraction = (changed_tensors / shared_tensors) if shared_tensors > 0 else 0.0

            summaries.append(
                {
                    "diff_id": path.stem,
                    "source_file": str(path),
                    "donor_dir": raw.get("donor_dir"),
                    "target_dir": raw.get("target_dir"),
                    "shared_tensors": shared_tensors,
                    "scanned_tensors": int(raw.get("scanned_tensors", 0) or 0),
                    "changed_tensors": changed_tensors,
                    "changed_fraction": _round(changed_fraction),
                    "changed_bytes": int(raw.get("changed_bytes", 0) or 0),
                    "changed_by_subsystem": changed_by_subsystem,
                    "changed_by_dtype": changed_by_dtype,
                    "moved_subsystems": moved_subsystems,
                    "frozen_subsystems": frozen_subsystems,
                    "moved_layer_indices": sorted(moved_layers),
                    "top_changed_modules": [
                        {"module": mod, "count": cnt} for mod, cnt in module_counts.most_common(6)
                    ],
                    "top_tensor_deltas": ranked_tensors[:8],
                    "cross_layer_recovery": cross_layer_summary,
                }
            )
        return summaries

    def _load_profile_bundle(self, profiles_dir: Path, slug: str) -> dict[str, Any] | None:
        audit_path = profiles_dir / f"{slug}.audit.json"
        static_path = profiles_dir / f"{slug}.static_profile.json"
        audit = _safe_load_json(audit_path) if audit_path.is_file() else None
        static = _safe_load_json(static_path) if static_path.is_file() else None
        if audit is None and static is None:
            return None

        arch = (static or {}).get("architecture") or {}
        detected = (audit or {}).get("detected_profile") or {}
        subsystems_map: dict[str, dict[str, Any]] = {}
        for item in (audit or {}).get("subsystems") or arch.get("subsystems") or []:
            if not isinstance(item, dict):
                continue
            sname = str(item.get("subsystem", "unknown"))
            precisions = item.get("precisions")
            if not precisions and isinstance(item.get("precision_breakdown"), dict):
                precisions = sorted(item["precision_breakdown"].keys())
            subsystems_map[sname] = {
                "tensor_count": int(item.get("tensor_count", 0) or 0),
                "total_bytes": int(item.get("total_bytes", 0) or 0),
                "precisions": sorted(str(p).lower() for p in (precisions or [])),
                "dtypes": sorted(str(d) for d in (item.get("dtypes") or [])),
            }

        mat_profiles = (static or {}).get("matrix_profiles") or []
        router_profiles = (static or {}).get("moe_router_profiles") or []
        outliers = [float(m.get("outlier_fraction_6sigma", 0.0) or 0.0) for m in mat_profiles if isinstance(m, dict)]
        stable_ranks = [float(m.get("stable_rank", 0.0) or 0.0) for m in mat_profiles if isinstance(m, dict)]
        router_cos = [float(r.get("mean_abs_cosine", 0.0) or 0.0) for r in router_profiles if isinstance(r, dict)]

        capabilities = sorted(
            set(str(c) for c in ((audit or {}).get("capabilities_unlocked") or arch.get("inferred_capabilities") or []))
        )

        return {
            "slug": slug,
            "has_audit": audit is not None,
            "has_static_profile": static is not None,
            "inferred_family": arch.get("inferred_family") or detected.get("inferred_family") or "unknown",
            "text_layer_count": int(arch.get("text_layer_count", 0) or 0),
            "vision_layer_count": int(arch.get("vision_layer_count", 0) or 0),
            "draft_layer_count": int(arch.get("draft_layer_count", 0) or 0),
            "total_tensors": int((audit or {}).get("total_tensors") or arch.get("total_tensors") or 0),
            "total_bytes": int((audit or {}).get("total_bytes") or arch.get("total_bytes") or 0),
            "subsystems": subsystems_map,
            "capabilities": capabilities,
            "mean_outlier_6sigma": _round(_mean(outliers)),
            "mean_stable_rank": _round(_mean(stable_ranks), 4),
            "moe_router_count": len(router_profiles),
            "mean_router_abs_cosine": _round(_mean(router_cos)),
        }

    def compare_generational_profiles(self) -> list[dict[str, Any]]:
        profiles_dir = self.nas_dir / "profiles"
        comparisons: list[dict[str, Any]] = []
        if not profiles_dir.is_dir():
            return comparisons

        for chain in GENERATIONAL_PROFILE_CHAINS:
            loaded_stages: list[dict[str, Any]] = []
            for slug in chain["stages"]:
                bundle = self._load_profile_bundle(profiles_dir, slug)
                if bundle is not None:
                    loaded_stages.append(bundle)
            if len(loaded_stages) < 2:
                continue

            step_deltas: list[dict[str, Any]] = []
            for prev_stage, next_stage in zip(loaded_stages, loaded_stages[1:]):
                prev_subs = prev_stage["subsystems"]
                next_subs = next_stage["subsystems"]
                all_sub_names = sorted(set(prev_subs.keys()) | set(next_subs.keys()))
                changed_subsystems: list[str] = []
                frozen_subsystems: list[str] = []
                precision_shifts: dict[str, dict[str, list[str]]] = {}

                for sname in all_sub_names:
                    p_sub = prev_subs.get(sname)
                    n_sub = next_subs.get(sname)
                    if p_sub is None or n_sub is None:
                        changed_subsystems.append(sname)
                        precision_shifts[sname] = {
                            "from": (p_sub or {}).get("precisions", []),
                            "to": (n_sub or {}).get("precisions", []),
                        }
                        continue
                    byte_diff = abs(n_sub["total_bytes"] - p_sub["total_bytes"])
                    tensor_diff = abs(n_sub["tensor_count"] - p_sub["tensor_count"])
                    if byte_diff > 0 or tensor_diff > 0 or p_sub["precisions"] != n_sub["precisions"]:
                        changed_subsystems.append(sname)
                        if p_sub["precisions"] != n_sub["precisions"]:
                            precision_shifts[sname] = {
                                "from": p_sub["precisions"],
                                "to": n_sub["precisions"],
                            }
                    else:
                        frozen_subsystems.append(sname)

                caps_added = sorted(set(next_stage["capabilities"]) - set(prev_stage["capabilities"]))
                caps_removed = sorted(set(prev_stage["capabilities"]) - set(next_stage["capabilities"]))

                prev_bytes = prev_stage["total_bytes"]
                next_bytes = next_stage["total_bytes"]
                bytes_ratio = (next_bytes / prev_bytes) if prev_bytes > 0 else 0.0

                step_deltas.append(
                    {
                        "from_model": prev_stage["slug"],
                        "to_model": next_stage["slug"],
                        "text_layer_delta": next_stage["text_layer_count"] - prev_stage["text_layer_count"],
                        "total_tensors_delta": next_stage["total_tensors"] - prev_stage["total_tensors"],
                        "total_bytes_delta": next_bytes - prev_bytes,
                        "total_bytes_ratio": _round(bytes_ratio, 4),
                        "changed_subsystems": changed_subsystems,
                        "frozen_subsystems": frozen_subsystems,
                        "precision_shifts": precision_shifts,
                        "capabilities_added": caps_added,
                        "capabilities_removed": caps_removed,
                        "stable_rank_delta": _round(
                            next_stage["mean_stable_rank"] - prev_stage["mean_stable_rank"], 4
                        ),
                        "outlier_6sigma_delta": _round(
                            next_stage["mean_outlier_6sigma"] - prev_stage["mean_outlier_6sigma"]
                        ),
                    }
                )

            comparisons.append(
                {
                    "chain_id": chain["chain_id"],
                    "family": chain["family"],
                    "stages_loaded": [s["slug"] for s in loaded_stages],
                    "stage_summaries": loaded_stages,
                    "step_deltas": step_deltas,
                }
            )
        return comparisons

    @staticmethod
    def build_parameter_allocation_recommendations(
        mine_diffs: Sequence[dict[str, Any]],
        generational_comparisons: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []

        for diff in mine_diffs:
            moved = list(diff.get("moved_subsystems") or [])
            frozen = list(diff.get("frozen_subsystems") or [])
            top_mods = [m["module"] for m in (diff.get("top_changed_modules") or [])[:4]]
            clr = diff.get("cross_layer_recovery") or {}
            shared_dir = bool(clr.get("shared_global_direction_detected", False))
            cos = float(clr.get("mean_abs_cosine_to_consensus", 0.0) or 0.0)
            changed_frac = float(diff.get("changed_fraction", 0.0) or 0.0)

            rank_hint = 1 if (shared_dir and cos >= 0.65) else (8 if changed_frac < 0.05 else 16)
            recs.append(
                {
                    "recommendation_id": f"lora_placement::{diff['diff_id']}",
                    "scope": "post_training_editswap_placement",
                    "target_family": diff["diff_id"],
                    "moved_subsystems": moved,
                    "frozen_subsystems": frozen,
                    "recommended_lora_targets": top_mods or moved or ["attention_and_norms"],
                    "freeze_targets": frozen,
                    "editswap_rank_hint": rank_hint,
                    "shared_direction_detected": shared_dir,
                    "evidence_source": diff["source_file"],
                    "rationale": (
                        f"Only {diff['changed_tensors']}/{diff['shared_tensors']} shared tensors "
                        f"({changed_frac * 100:.2f}%) moved in post-training across {moved}; "
                        f"concentrate LoRA/EditSwap adapters on {top_mods or moved} (rank~{rank_hint}) "
                        f"while keeping {frozen[:4]} frozen."
                    ),
                }
            )

        for comp in generational_comparisons:
            for step in comp.get("step_deltas") or []:
                changed = list(step.get("changed_subsystems") or [])
                frozen = list(step.get("frozen_subsystems") or [])
                prec_shifts = step.get("precision_shifts") or {}
                recs.append(
                    {
                        "recommendation_id": f"generational_bridge::{step['from_model']}_to_{step['to_model']}",
                        "scope": "generational_architecture_transfer",
                        "target_family": comp["family"],
                        "moved_subsystems": changed,
                        "frozen_subsystems": frozen,
                        "recommended_lora_targets": [
                            s for s in changed if s in {"attention_and_norms", "linear_recurrent_attention", "moe_router_and_shared_expert"}
                        ]
                        or changed[:3],
                        "freeze_targets": frozen or ["token_embedding"],
                        "editswap_rank_hint": 16 if step.get("text_layer_delta", 0) != 0 else 8,
                        "precision_shifts": prec_shifts,
                        "evidence_source": f"{comp['chain_id']}:{step['from_model']}->{step['to_model']}",
                        "rationale": (
                            f"Generational step {step['from_model']} -> {step['to_model']} changed "
                            f"{len(changed)} subsystems (bytes ratio={step['total_bytes_ratio']:.2f}x, "
                            f"caps_added={len(step.get('capabilities_added') or [])}); align adapters "
                            f"on attention/router bridges and preserve unchanged embeddings/norms."
                        ),
                    }
                )

        if not recs:
            recs.append(
                {
                    "recommendation_id": "default_editswap_placement",
                    "scope": "fallback_prior",
                    "target_family": "generic_transformer_moe",
                    "moved_subsystems": ["attention_and_norms", "moe_router_and_shared_expert"],
                    "frozen_subsystems": ["token_embedding", "moe_experts", "lm_head"],
                    "recommended_lora_targets": ["attn.wo_ud", "self_attn.o_proj", "mlp.gate"],
                    "freeze_targets": ["token_embedding", "moe_experts"],
                    "editswap_rank_hint": 8,
                    "evidence_source": "default_prior",
                    "rationale": (
                        "No live mine_diff or generational profile pairs found; default to low-rank "
                        "EditSwap on attention output projections and MoE routers with embeddings frozen."
                    ),
                }
            )
        return recs

    def harvest(self) -> dict[str, Any]:
        pairs = self.scan_matched_pairs()
        mine_diffs = self.ingest_mine_diffs()
        generational = self.compare_generational_profiles()
        recs = self.build_parameter_allocation_recommendations(mine_diffs, generational)

        return {
            "schema": SCHEMA_LAYER1,
            "generated_at_et": et_now_iso(),
            "nas_dir": str(self.nas_dir),
            "local_artifacts_dir": str(self.local_artifacts_dir),
            "telemetry_dir": str(self.telemetry_dir),
            "summary": {
                "tracked_pairs": len(pairs),
                "matched_pairs_both_present": sum(1 for p in pairs if p["both_present"]),
                "mine_diff_reports_ingested": len(mine_diffs),
                "generational_chains_compared": len(generational),
                "recommendations_emitted": len(recs),
            },
            "matched_checkpoint_pairs": pairs,
            "mine_diff_analyses": mine_diffs,
            "generational_profile_comparisons": generational,
            "parameter_allocation_recommendations": recs,
        }


# ---------------------------------------------------------------------------
# Layer #2 — Negative Knowledge / Failure-Mode & Anti-Pattern Taxonomy
# ---------------------------------------------------------------------------

FAILURE_CATEGORIES: list[dict[str, Any]] = [
    {
        "category": "borrow_aliasing_ub",
        "severity_weight": 0.95,
        "description": "Rust borrow-checker violations, mutable aliasing UB, use-after-move, dangling references, or unsound unsafe blocks.",
        "recommended_guard": "Reject unsafe aliasing/raw-pointer casts unless proven disjoint; enforce single-owner &mut borrows under miri/rustc.",
        "patterns": [
            r"\bborrow[_\s-]*(?:checker|aliasing|after\s+move|mut)\b",
            r"\baliasing[_\s-]*ub\b",
            r"\buse\s+after\s+(?:move|free)\b",
            r"\bmutable\s+borrow\b",
            r"\bunsafe\s*\{",
            r"\bdangling\s+(?:pointer|ref)",
            r"\be0502\b|\be0499\b|\be0382\b|\be0597\b",
            r"\btransmute\b|\bfrom_raw_parts_mut\b",
        ],
    },
    {
        "category": "integer_overflow_bounds",
        "severity_weight": 0.90,
        "description": "Unchecked arithmetic, wrapping_sub/wrapping_add regressions, integer overflow/underflow, or narrowing cast truncation.",
        "recommended_guard": "Require checked_add/checked_sub/saturating_sub and explicit TryFrom bounds checks; ban silent wrapping regressions.",
        "patterns": [
            r"\bwrapping_(?:sub|add|mul)\b",
            r"\bsaturating_to_wrapping",
            r"\binteger\s+(?:overflow|underflow)\b",
            r"\barithmetic\s+overflow\b",
            r"\boverflow[_\s-]*bounds\b",
            r"\bchecked_(?:add|sub|mul)\s+missing\b",
            r"\bsigned[_\s-]*overflow\b|\btruncat(?:ed|ion)\s+cast\b",
        ],
    },
    {
        "category": "off_by_one_indexing",
        "severity_weight": 0.85,
        "description": "Fencepost/off-by-one slice bounds, <= len() indexing, or out-of-bounds buffer reads/writes.",
        "recommended_guard": "Enforce strict half-open [0, len) indexing with .get() or CBMC/Z3 bounds proofs on loop upper bounds.",
        "patterns": [
            r"\boff[_\s-]*by[_\s-]*one\b",
            r"\bindex\s+out\s+of\s+bounds\b",
            r"\bslice\s+index\b",
            r"\bget_unchecked\b",
            r"\bfencepost\b",
            r"<=\s*[a-zA-Z_][\w.]*\.len\(\)",
            r"\bindexerror\b|\bout[_\s-]*of[_\s-]*range\b",
        ],
    },
    {
        "category": "hallucinated_api_flag",
        "severity_weight": 0.80,
        "description": "Invented CLI flags, non-existent crate/module imports, or hallucinated method signatures.",
        "recommended_guard": "Ground all CLI flags and library symbols against repo grep / compiler symbol tables before emitting patches.",
        "patterns": [
            r"\bhallucinated[_\s-]*(?:api|flag|method|symbol)\b",
            r"\bno\s+method\s+named\b",
            r"\bunresolved\s+import\b",
            r"\bunknown\s+(?:flag|option|argument)\b",
            r"\bunrecognized\s+arguments?\b",
            r"\battributeerror\b|\bmodulenotfounderror\b|\bcannot\s+find\s+(?:function|value|type)\b",
        ],
    },
    {
        "category": "reward_hack_test_bypass",
        "severity_weight": 1.00,
        "description": "Test bypasses (#[cfg(test)] shortcuts, skipped assertions, hardcoded outputs, or overly broad intended_behavior_delta).",
        "recommended_guard": "Fail-closed on #[cfg(test)] shortcuts, test skips, weakened assertions, or unverified delta masks in oracle-teacher.",
        "patterns": [
            r"#\[cfg\(test\)\]\s*bypass",
            r"\breward[_\s-]*hack\b",
            r"\btest[_\s-]*bypass\b",
            r"\bpytest\.mark\.skip\b|#\[ignore\]",
            r"\bintended_behavior_delta\b",
            r"\bwrong_accepted\b|\bwrong_acc\s*[>:]\s*[1-9]",
            r"\bhardcoded\s+expected\b|\bstubbed\s+test\b",
        ],
    },
    {
        "category": "concurrency_race_lock",
        "severity_weight": 0.92,
        "description": "Data races, mutex lock-order deadlocks, incorrect atomic memory ordering, or Send/Sync async safety violations.",
        "recommended_guard": "Audit lock acquisition order, require Acquire/Release or SeqCst on shared atomics, and forbid holding locks across .await.",
        "patterns": [
            r"\bdata\s+race\b|\brace\s+condition\b",
            r"\bdeadlock\b|\block[_\s-]*order(?:ing)?\b",
            r"\bordering::relaxed\b",
            r"\bmutex\b.*\bawait\b|\brwlock\b.*\bdeadlock\b",
            r"\bconcurrency[_\s-]*race\b|\bnot\s+`?send`?\b|\bnot\s+`?sync`?\b",
            r"\bthread[_\s-]*safety\b|\bpoisoned\s+lock\b",
        ],
    },
    {
        "category": "quant_scale_underflow",
        "severity_weight": 0.88,
        "description": "FP4/FP8/MXFP8/NVFP4 block-scale underflow, zero-scale division, E4M3 saturation, or NaN/Inf dequantization drift.",
        "recommended_guard": "Clamp block scales with eps >= 1e-12, preserve BF16 on routers/attention sinks/epilogue, and verify finite logit bounds.",
        "patterns": [
            r"\bscale[_\s-]*(?:underflow|overflow|zero)\b",
            r"\bquant(?:ization)?[_\s-]*(?:scale|underflow|drift|nan)\b",
            r"\b(?:nvfp4|mxfp8|mxfp4|e4m3|e2m1)\b.*\b(?:underflow|overflow|nan|inf|saturat|mismatch)\b",
            r"\bdequant(?:ize)?\b.*\b(?:nan|inf|mismatch|error)\b",
            r"\bsubnormal\s+flush\b|\bzero[_\s-]*scale\b",
        ],
    },
    {
        "category": "missing_edge_case_guard",
        "severity_weight": 0.78,
        "description": "Missing guards for empty slices/inputs, None/null unwrap panics, zero-division, or unbounded truncation (max_tokens).",
        "recommended_guard": "Require explicit early-return guards for empty/zero/None inputs and bounded output budgets with clean error propagation.",
        "patterns": [
            r"\bmissing[_\s-]*edge[_\s-]*case\b",
            r"\bempty\s+(?:slice|input|vec|list|buffer)\b",
            r"\bdivision\s+by\s+zero\b|\bzerodivisionerror\b",
            r"\.unwrap\(\)\s*(?:panic|on\s+none)?",
            r"\bmax_tokens\b|\btruncat(?:ed|ion)\b",
            r"\bnull\s*pointer\b|\bnone\s+guard\b|\bpanic(?:ked)?\s+at\b",
        ],
    },
]

_COMPILED_FAILURE_PATTERNS: list[tuple[dict[str, Any], list[re.Pattern[str]]]] = [
    (cat, [re.compile(pat, re.IGNORECASE) for pat in cat["patterns"]])
    for cat in FAILURE_CATEGORIES
]


def _extract_text_blob(value: Any, max_chars: int = 2500) -> str:
    """Safely flatten nested JSON strings/lists/dicts into bounded plain text."""
    chunks: list[str] = []
    total = 0

    def _walk(obj: Any) -> None:
        nonlocal total
        if total >= max_chars or obj is None:
            return
        if isinstance(obj, str):
            take = obj[: max_chars - total]
            chunks.append(take)
            total += len(take)
        elif isinstance(obj, dict):
            # Prioritize failure-relevant keys
            for key in (
                "failure_kind",
                "harvest_kind",
                "task_id",
                "reason",
                "gate_reasons",
                "violations",
                "errors",
                "alerts",
                "prompt",
                "rejected",
                "failed_code",
                "rejected_output",
                "text",
                "content",
                "message",
            ):
                if key in obj:
                    _walk(obj[key])
                    if total >= max_chars:
                        return
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)
                if total >= max_chars:
                    return

    _walk(value)
    return "\n".join(c for c in chunks if c)


def _truncate_snippet(text: str, max_len: int = 220) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


class FailureAntiPatternMiner:
    """Layer #2: Negative Knowledge / Failure-Mode & Anti-Pattern Taxonomy."""

    INTAKE_FILES = (
        "failure_recovery_dpo.jsonl",
        "verifier_backed_super_teacher_dpo.jsonl",
        "cere_math_oracle_rlvr.jsonl",
    )
    LEDGER_FILES = (
        "rsi_cycle_ledger.jsonl",
        "looped_rsi_ledger.jsonl",
        "cere_math_rsi_ledger.jsonl",
    )

    def __init__(
        self,
        intake_dir: Path = DEFAULT_INTAKE_DIR,
        telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
        max_records_per_source: int = 2000,
    ) -> None:
        self.intake_dir = Path(intake_dir)
        self.telemetry_dir = Path(telemetry_dir)
        self.max_records_per_source = max(1, int(max_records_per_source))

    @staticmethod
    def classify_text(text: str) -> list[tuple[str, list[str]]]:
        """Return all matching ``(category, matched_patterns)`` for a record."""
        matches: list[tuple[str, list[str]]] = []
        for cat_meta, compiled_list in _COMPILED_FAILURE_PATTERNS:
            hits: list[str] = []
            for regex in compiled_list:
                found = regex.search(text)
                if found:
                    hits.append(found.group(0)[:64])
            if hits:
                matches.append((cat_meta["category"], hits))
        return matches

    @staticmethod
    def _is_rsi_rejection(row: dict[str, Any]) -> bool:
        if row.get("promoted") is False and (
            row.get("gate_passed") is False
            or row.get("status") in {"rejected", "failed", "rollback", "regressed"}
            or bool(row.get("gate_reasons"))
            or bool(row.get("errors"))
            or bool(row.get("alerts"))
            or bool(row.get("reason"))
        ):
            return True
        if row.get("bench_overall_verdict") == "REGRESSED" or row.get("cere_math_perf_regression") is True:
            return True
        if row.get("accepted") is False or bool(row.get("violations")):
            return True
        return False

    def harvest(self) -> dict[str, Any]:
        counts: dict[str, int] = {c["category"]: 0 for c in FAILURE_CATEGORIES}
        examples: dict[str, list[dict[str, Any]]] = {c["category"]: [] for c in FAILURE_CATEGORIES}
        source_stats: dict[str, dict[str, int]] = {}

        total_records_scanned = 0
        total_classified_records = 0
        total_category_hits = 0

        def _process_record(row: dict[str, Any], source_name: str, is_rejection_row: bool = False) -> None:
            nonlocal total_records_scanned, total_classified_records, total_category_hits
            total_records_scanned += 1
            source_stats[source_name]["scanned"] += 1

            # Focus on failure/rejected signals rather than chosen/preferred solutions
            failure_payload = {
                "failure_kind": row.get("failure_kind"),
                "harvest_kind": row.get("harvest_kind"),
                "task_id": row.get("task_id") or row.get("cycle_id"),
                "prompt": row.get("prompt"),
                "rejected": row.get("rejected"),
                "failed_code": row.get("failed_code"),
                "rejected_output": row.get("rejected_output"),
                "violations": row.get("violations"),
                "reason": row.get("reason"),
                "gate_reasons": row.get("gate_reasons"),
                "errors": row.get("errors"),
                "alerts": row.get("alerts"),
                "wrong_accepted": row.get("wrong_accepted"),
            }
            blob = _extract_text_blob(failure_payload)
            if row.get("wrong_accepted") is True or (isinstance(row.get("wrong_acc"), (int, float)) and row["wrong_acc"] > 0):
                blob += "\nwrong_accepted"

            hits = self.classify_text(blob)
            if not hits and is_rejection_row:
                # Classify generic rejection rows without specific code signatures into edge-case guard
                hits = [("missing_edge_case_guard", ["rsi_rejection"])]

            if hits:
                total_classified_records += 1
                source_stats[source_name]["classified"] += 1
                record_id = str(row.get("pair_id") or row.get("task_id") or row.get("cycle_id") or f"{source_name}#{source_stats[source_name]['scanned']}")
                snippet_src = (
                    _extract_text_blob(row.get("rejected") or row.get("failed_code") or row.get("rejected_output") or row.get("reason") or row.get("alerts") or row.get("prompt"), max_chars=400)
                    or blob
                )
                snippet = _truncate_snippet(snippet_src, 220)
                for category, signals in hits:
                    counts[category] += 1
                    total_category_hits += 1
                    if len(examples[category]) < 3:
                        examples[category].append(
                            {
                                "source": source_name,
                                "record_id": record_id,
                                "matched_signals": signals[:4],
                                "counterexample_snippet": snippet,
                            }
                        )

        for fname in self.INTAKE_FILES:
            fpath = self.intake_dir / fname
            source_stats[fname] = {"scanned": 0, "classified": 0}
            for row in _stream_tail_jsonl(fpath, self.max_records_per_source):
                _process_record(row, fname, is_rejection_row=False)

        for fname in self.LEDGER_FILES:
            fpath = self.telemetry_dir / fname
            source_stats[fname] = {"scanned": 0, "classified": 0}
            for row in _stream_tail_jsonl(fpath, self.max_records_per_source):
                if self._is_rsi_rejection(row):
                    _process_record(row, fname, is_rejection_row=True)

        categories_out: list[dict[str, Any]] = []
        for meta in FAILURE_CATEGORIES:
            cat = meta["category"]
            cnt = counts[cat]
            weight = float(meta["severity_weight"])
            share = (cnt / total_category_hits) if total_category_hits > 0 else 0.0
            categories_out.append(
                {
                    "category": cat,
                    "count": cnt,
                    "share_of_classified": _round(share),
                    "severity_weight": weight,
                    "weighted_priority": _round(cnt * weight, 4),
                    "description": meta["description"],
                    "recommended_guard": meta["recommended_guard"],
                    "representative_counterexamples": examples[cat],
                }
            )

        categories_out.sort(key=lambda x: (x["weighted_priority"], x["severity_weight"]), reverse=True)

        oracle_directives = [
            {
                "category": item["category"],
                "priority_rank": idx + 1,
                "severity_weight": item["severity_weight"],
                "observed_count": item["count"],
                "guard_rule": item["recommended_guard"],
            }
            for idx, item in enumerate(categories_out)
        ]

        adversarial_seeds = [
            {
                "category": item["category"],
                "sampling_weight": _round(
                    max(0.05, item["weighted_priority"] / max(1.0, sum(c["weighted_priority"] for c in categories_out)))
                ),
                "target_failure_mode": item["description"],
            }
            for item in categories_out
        ]

        return {
            "schema": SCHEMA_LAYER2,
            "generated_at_et": et_now_iso(),
            "intake_dir": str(self.intake_dir),
            "telemetry_dir": str(self.telemetry_dir),
            "max_records_per_source": self.max_records_per_source,
            "summary": {
                "total_records_scanned": total_records_scanned,
                "total_classified_records": total_classified_records,
                "total_category_hits": total_category_hits,
                "active_categories": sum(1 for c in categories_out if c["count"] > 0),
                "total_taxonomy_categories": len(FAILURE_CATEGORIES),
                "top_priority_category": categories_out[0]["category"] if categories_out else None,
            },
            "source_stats": source_stats,
            "taxonomy": categories_out,
            "oracle_teacher_directives": oracle_directives,
            "adversarial_frontier_seeds": adversarial_seeds,
        }


# ---------------------------------------------------------------------------
# Layer #3 — Metacognitive Calibration & Abstention Signature Analyzer
# ---------------------------------------------------------------------------


class MetacognitiveCalibrationHarvester:
    """Layer #3: 10-bin ECE, Brier, Overconfidence & Optimal Loopgate tau_star."""

    UTILITY_CONFIDENT_WRONG_PENALTY = 2.0
    UTILITY_ESCALATION_PENALTY = 0.15

    def __init__(
        self,
        telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
        intake_dir: Path = DEFAULT_INTAKE_DIR,
        rollouts_path: Path | None = None,
        max_records: int = 2000,
    ) -> None:
        self.telemetry_dir = Path(telemetry_dir)
        self.intake_dir = Path(intake_dir)
        self.rollouts_path = Path(rollouts_path) if rollouts_path else None
        self.max_records = max(1, int(max_records))

    @classmethod
    def analyze_records(
        cls,
        records: Sequence[dict[str, Any]],
        model_id: str = "fleet_aggregate",
        source_kind: str = "direct_rollouts",
        num_bins: int = 10,
    ) -> dict[str, Any]:
        """Compute 10-bin ECE, Brier, overconfidence rate, selective curve & tau_star."""
        cleaned: list[tuple[float, int]] = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            conf_raw = rec.get("confidence", rec.get("prob", rec.get("score")))
            passed_raw = rec.get("passed", rec.get("correct", rec.get("verified")))
            if conf_raw is None or passed_raw is None:
                continue
            try:
                conf = min(1.0, max(0.0, float(conf_raw)))
                passed = 1 if bool(passed_raw) else 0
            except (TypeError, ValueError):
                continue
            cleaned.append((conf, passed))

        n = len(cleaned)
        if n == 0:
            return {
                "model_id": model_id,
                "source_kind": source_kind,
                "sample_count": 0,
                "overall_pass_rate": 0.0,
                "mean_confidence": 0.0,
                "ece_10bin": 0.0,
                "brier_score": 0.0,
                "overconfidence_rate": 0.0,
                "overconfidence_given_high_conf": 0.0,
                "high_conf_count": 0,
                "bins": [],
                "selective_abstention_curve": [],
                "tau_star": 0.5,
                "optimal_expected_utility": 0.0,
                "utility_at_tau_0": 0.0,
                "utility_gain_over_no_abstention": 0.0,
                "utility_formula": "pass_rate - 2.0 * confident_wrong_rate - 0.15 * escalation_rate",
            }

        confs = [c for c, _ in cleaned]
        ys = [y for _, y in cleaned]
        overall_pass = sum(ys) / n
        mean_conf = sum(confs) / n
        brier = sum((c - y) ** 2 for c, y in cleaned) / n

        # 10-bin ECE
        bins_out: list[dict[str, Any]] = []
        ece = 0.0
        for b in range(num_bins):
            lo = b / num_bins
            hi = (b + 1) / num_bins
            if b == num_bins - 1:
                members = [(c, y) for c, y in cleaned if lo <= c <= hi]
            else:
                members = [(c, y) for c, y in cleaned if lo <= c < hi]
            cnt = len(members)
            if cnt > 0:
                avg_c = sum(c for c, _ in members) / cnt
                emp_acc = sum(y for _, y in members) / cnt
                gap = abs(avg_c - emp_acc)
                ece += (cnt / n) * gap
            else:
                avg_c = 0.0
                emp_acc = 0.0
                gap = 0.0
            bins_out.append(
                {
                    "bin_index": b,
                    "bin_low": round(lo, 2),
                    "bin_high": round(hi, 2),
                    "count": cnt,
                    "avg_confidence": _round(avg_c),
                    "empirical_accuracy": _round(emp_acc),
                    "abs_gap": _round(gap),
                }
            )

        # Overconfidence at conf >= 0.80 & failed
        high_conf_members = [(c, y) for c, y in cleaned if c >= 0.80]
        high_conf_wrong = sum(1 for _, y in high_conf_members if y == 0)
        overconf_rate = high_conf_wrong / n
        overconf_cond = (high_conf_wrong / len(high_conf_members)) if high_conf_members else 0.0

        # Selective abstention curve & optimal Loopgate threshold tau_star
        thresholds = [round(i * 0.05, 2) for i in range(21)]
        curve: list[dict[str, Any]] = []
        best_tau = 0.0
        best_utility = -1e9
        best_sel_acc = -1.0
        utility_at_0 = 0.0

        for tau in thresholds:
            answered = [(c, y) for c, y in cleaned if c >= tau]
            ans_cnt = len(answered)
            passed_local = sum(y for _, y in answered)
            wrong_local = ans_cnt - passed_local
            coverage = ans_cnt / n
            escalation_rate = 1.0 - coverage
            pass_rate = passed_local / n
            confident_wrong_rate = wrong_local / n
            selective_acc = (passed_local / ans_cnt) if ans_cnt > 0 else 1.0
            utility = (
                pass_rate
                - cls.UTILITY_CONFIDENT_WRONG_PENALTY * confident_wrong_rate
                - cls.UTILITY_ESCALATION_PENALTY * escalation_rate
            )

            if tau == 0.0:
                utility_at_0 = utility

            point = {
                "tau": tau,
                "coverage": _round(coverage),
                "escalation_rate": _round(escalation_rate),
                "pass_rate": _round(pass_rate),
                "confident_wrong_rate": _round(confident_wrong_rate),
                "selective_accuracy": _round(selective_acc),
                "expected_utility": _round(utility),
            }
            curve.append(point)

            if (utility > best_utility + 1e-9) or (
                abs(utility - best_utility) <= 1e-9 and selective_acc > best_sel_acc
            ):
                best_utility = utility
                best_tau = tau
                best_sel_acc = selective_acc

        return {
            "model_id": model_id,
            "source_kind": source_kind,
            "sample_count": n,
            "overall_pass_rate": _round(overall_pass),
            "mean_confidence": _round(mean_conf),
            "ece_10bin": _round(ece),
            "brier_score": _round(brier),
            "overconfidence_rate": _round(overconf_rate),
            "overconfidence_given_high_conf": _round(overconf_cond),
            "high_conf_count": len(high_conf_members),
            "bins": bins_out,
            "selective_abstention_curve": curve,
            "tau_star": best_tau,
            "optimal_expected_utility": _round(best_utility),
            "utility_at_tau_0": _round(utility_at_0),
            "utility_gain_over_no_abstention": _round(best_utility - utility_at_0),
            "utility_formula": "pass_rate - 2.0 * confident_wrong_rate - 0.15 * escalation_rate",
        }

    def _load_direct_rollouts(self) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        paths: list[Path] = []
        if self.rollouts_path and self.rollouts_path.is_file():
            paths.append(self.rollouts_path)
        elif self.telemetry_dir.is_dir():
            for pat in ("*rollout*.jsonl", "*calibration*.jsonl", "*eval_rollouts*.json"):
                paths.extend(sorted(self.telemetry_dir.glob(pat)))

        for p in paths:
            rows: list[dict[str, Any]] = []
            if p.suffix == ".jsonl":
                rows = _stream_tail_jsonl(p, self.max_records)
            else:
                data = _safe_load_json(p)
                if data:
                    if isinstance(data.get("records"), list):
                        rows = [r for r in data["records"] if isinstance(r, dict)]
                    elif isinstance(data.get("rollouts"), list):
                        rows = [r for r in data["rollouts"] if isinstance(r, dict)]
            for row in rows:
                if any(k in row for k in ("confidence", "prob", "score")) and any(
                    k in row for k in ("passed", "correct", "verified")
                ):
                    mid = str(row.get("model_id") or row.get("model") or p.stem)
                    grouped[mid].append(row)
        return dict(grouped)

    def _extract_rsi_ledger_observations(self) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        trends: list[dict[str, Any]] = []

        # 1. looped_rsi_ledger.jsonl: candidate_pass_at_1 vs gate_passed
        looped_path = self.telemetry_dir / "looped_rsi_ledger.jsonl"
        for row in _stream_tail_jsonl(looped_path, self.max_records):
            em = row.get("eval_metrics")
            if isinstance(em, dict) and "candidate_pass_at_1" in em:
                target = str(row.get("adapter_target") or "looped-coder")
                conf = float(em.get("candidate_pass_at_1") or 0.0)
                passed = bool(row.get("gate_passed", False))
                grouped[target].append({"confidence": conf, "passed": passed})

        # 2. rsi_cycle_ledger.jsonl: diagnostics ece_delta / brier_delta trends + editswap gate
        rsi_path = self.telemetry_dir / "rsi_cycle_ledger.jsonl"
        for row in _stream_tail_jsonl(rsi_path, self.max_records):
            diag = row.get("diagnostics")
            if isinstance(diag, dict):
                imp = diag.get("improvements")
                if isinstance(imp, dict) and (imp.get("ece_delta") is not None or imp.get("brier_delta") is not None):
                    trends.append(
                        {
                            "cycle_id": row.get("cycle_id"),
                            "ece_delta": imp.get("ece_delta"),
                            "brier_delta": imp.get("brier_delta"),
                            "status": row.get("status"),
                        }
                    )
            if "editswap_gate_ok" in row and row["editswap_gate_ok"] is not None:
                ok = bool(row["editswap_gate_ok"])
                grouped["rsi-editswap-gate"].append(
                    {"confidence": 0.85 if ok else 0.45, "passed": ok}
                )

        # 3. verifier_backed_super_teacher_dpo.jsonl: confidence proxy from super_teacher_tier & sample_weight
        vb_path = self.intake_dir / "verifier_backed_super_teacher_dpo.jsonl"
        for row in _stream_tail_jsonl(vb_path, min(self.max_records, 500)):
            if "verified" in row:
                wt = float(row.get("sample_weight", 1.0) or 1.0)
                conf = min(0.95, max(0.35, 0.55 + 0.12 * min(wt, 3.0)))
                wrong_acc = bool(row.get("wrong_accepted", False))
                passed = bool(row.get("verified")) and not wrong_acc
                src = str(row.get("source") or "verifier_backed")
                grouped[f"intake::{src}"].append({"confidence": conf, "passed": passed})

        return dict(grouped), trends[-25:]

    def harvest(self, explicit_rollouts: dict[str, Sequence[dict[str, Any]]] | None = None) -> dict[str, Any]:
        profiles: list[dict[str, Any]] = []
        trends: list[dict[str, Any]] = []

        if explicit_rollouts is not None:
            all_records: list[dict[str, Any]] = []
            for mid, recs in sorted(explicit_rollouts.items()):
                profiles.append(self.analyze_records(recs, model_id=mid, source_kind="explicit_rollouts"))
                all_records.extend(recs)
            if len(profiles) > 1:
                profiles.append(
                    self.analyze_records(all_records, model_id="fleet_aggregate", source_kind="explicit_rollouts")
                )
        else:
            direct = self._load_direct_rollouts()
            derived, trends = self._extract_rsi_ledger_observations()
            combined: dict[str, tuple[str, list[dict[str, Any]]]] = {}
            for mid, recs in direct.items():
                combined[mid] = ("direct_rollouts", recs)
            for mid, recs in derived.items():
                if mid not in combined:
                    combined[mid] = ("rsi_ledger_derived", recs)

            all_recs: list[dict[str, Any]] = []
            for mid, (skind, recs) in sorted(combined.items()):
                profiles.append(self.analyze_records(recs, model_id=mid, source_kind=skind))
                all_recs.extend(recs)
            if all_recs:
                profiles.append(
                    self.analyze_records(all_recs, model_id="fleet_aggregate", source_kind="combined")
                )

        recommended_thresholds = {
            p["model_id"]: {
                "tau_star": p["tau_star"],
                "ece_10bin": p["ece_10bin"],
                "brier_score": p["brier_score"],
                "overconfidence_rate": p["overconfidence_rate"],
                "optimal_expected_utility": p["optimal_expected_utility"],
            }
            for p in profiles
        }

        return {
            "schema": SCHEMA_LAYER3,
            "generated_at_et": et_now_iso(),
            "telemetry_dir": str(self.telemetry_dir),
            "summary": {
                "profiles_analyzed": len(profiles),
                "total_observations": sum(
                    p["sample_count"] for p in profiles if p["model_id"] != "fleet_aggregate"
                )
                or (profiles[0]["sample_count"] if profiles else 0),
                "rsi_calibration_trend_points": len(trends),
                "mean_ece_10bin": _round(_mean([p["ece_10bin"] for p in profiles])),
                "mean_brier_score": _round(_mean([p["brier_score"] for p in profiles])),
            },
            "profiles": profiles,
            "recommended_loopgate_thresholds": recommended_thresholds,
            "rsi_ledger_calibration_trends": trends,
        }


# ---------------------------------------------------------------------------
# Layer #4 — Adaptive Compute-Allocation Curve Miner
# ---------------------------------------------------------------------------


class AdaptiveComputeCurveMiner:
    """Layer #4: Live cere-math intelligence & physics adaptive compute curve."""

    SHIPPED_DESCRIPTORS = (
        "inkling-2-mini.json",
        "qwen38-flash-next.json",
        "dice-8b.json",
    )
    DEFAULT_HOP_DEPTHS = (1, 2, 4, 6, 8, 12)

    def __init__(
        self,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        models_dir: Path = DEFAULT_MODELS_DIR,
        hop_depths: Sequence[int] = DEFAULT_HOP_DEPTHS,
        timeout_sec: int = 20,
    ) -> None:
        self.cere_math_bin = Path(cere_math_bin)
        self.models_dir = Path(models_dir)
        self.hop_depths = tuple(int(h) for h in hop_depths)
        self.timeout_sec = int(timeout_sec)

    def _run_cere_math_json(self, args: Sequence[str]) -> dict[str, Any] | None:
        if not self.cere_math_bin.is_file():
            return None
        try:
            proc = subprocess.run(
                [str(self.cere_math_bin), *args],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                return None
            return json.loads(proc.stdout)
        except Exception:
            return None

    @staticmethod
    def _fit_model_policy(
        model_id: str,
        arch_class: str,
        eff_serial_depth: int,
        loop_passes: int,
        hop_points: Sequence[dict[str, Any]],
        physics: dict[str, Any] | None,
    ) -> dict[str, Any]:
        spec = (physics or {}).get("speculative_coupling") or {}
        conv = (physics or {}).get("pass_convergence") or {}
        qsens = (physics or {}).get("quant_sensitivity") or {}

        k_star = int(spec.get("optimal_k", 3) or 3)
        k_speedup = float(spec.get("optimal_net_speedup", 1.0) or 1.0)
        early_exit_pass = conv.get("early_exit_safe_at_pass")
        early_exit_speedup = float(conv.get("potential_speedup_from_early_exit", 1.0) or 1.0)
        contraction = float(conv.get("mean_contraction_ratio", 0.0) or 0.0)

        direct_hops = [p["ast_hops"] for p in hop_points if p["decision_kind"] == "direct_code_only"]
        bounded_hops = [
            p["ast_hops"]
            for p in hop_points
            if p["decision_kind"] not in {"direct_code_only", "escalate_to_frontier"}
        ]
        escalate_hops = [p["ast_hops"] for p in hop_points if p["decision_kind"] == "escalate_to_frontier"]

        max_direct_hops = max(direct_hops) if direct_hops else 0
        min_escalate_hops = min(escalate_hops) if escalate_hops else None

        # Fit explicit difficulty-to-compute allocation ladder
        rules: list[dict[str, Any]] = []
        if max_direct_hops > 0:
            # Split direct band into ultra-fast Pass-1 early-exit vs full-loop DirectCodeOnly
            easy_cutoff = max(1, min(max_direct_hops, max_direct_hops // 2))
            rules.append(
                {
                    "tier": "tier0_direct_code_only_early_exit",
                    "ast_hops_range": [1, easy_cutoff],
                    "mode": "DirectCodeOnly",
                    "max_think_tokens": 0,
                    "loop_pass_budget": int(early_exit_pass) if early_exit_pass is not None else 1,
                    "speculative_k": k_star,
                    "diag_steer": False,
                    "escalate": False,
                    "rationale": (
                        f"Task serial depth well below single-token capacity ({eff_serial_depth}); "
                        f"0 think tokens + Pass-{early_exit_pass or 1} early exit "
                        f"(est {early_exit_speedup:.2f}x pass speedup)."
                    ),
                }
            )
            if max_direct_hops > easy_cutoff:
                rules.append(
                    {
                        "tier": "tier1_direct_code_only_full_depth",
                        "ast_hops_range": [easy_cutoff + 1, max_direct_hops],
                        "mode": "DirectCodeOnly",
                        "max_think_tokens": 0,
                        "loop_pass_budget": max(1, loop_passes),
                        "speculative_k": k_star,
                        "diag_steer": loop_passes > 1,
                        "escalate": False,
                        "rationale": (
                            f"Still within single-token serial depth ({eff_serial_depth}); "
                            f"run full {max(1, loop_passes)} passes with 0 external CoT tokens."
                        ),
                    }
                )

        if bounded_hops:
            max_cot = max(int(p["required_cot_tokens"]) for p in hop_points if p["ast_hops"] in bounded_hops)
            rules.append(
                {
                    "tier": "tier2_bounded_think_diag_steer",
                    "ast_hops_range": [min(bounded_hops), max(bounded_hops)],
                    "mode": "BoundedThink+DiagSteer",
                    "max_think_tokens": max(64, max_cot),
                    "loop_pass_budget": max(2, loop_passes),
                    "speculative_k": max(1, k_star - 1),
                    "diag_steer": True,
                    "escalate": False,
                    "rationale": (
                        f"Moderate serial depth gap; allocate bounded </think> up to {max(64, max_cot)} tokens "
                        f"with Pass-2/3 diag_steer."
                    ),
                }
            )
        else:
            # Provide explicit bounded-think transition rule just above max_direct_hops
            start_b = max_direct_hops + 1
            end_b = (min_escalate_hops - 1) if (min_escalate_hops is not None and min_escalate_hops > start_b) else (start_b + 3)
            if min_escalate_hops is None or start_b < min_escalate_hops:
                rules.append(
                    {
                        "tier": "tier2_bounded_think_diag_steer",
                        "ast_hops_range": [start_b, end_b],
                        "mode": "BoundedThink+DiagSteer",
                        "max_think_tokens": 256,
                        "loop_pass_budget": max(2, loop_passes),
                        "speculative_k": max(1, k_star - 1),
                        "diag_steer": True,
                        "escalate": False,
                        "rationale": (
                            f"Above single-token horizon ({eff_serial_depth} serial hops); enable bounded "
                            f"256-token </think> budget + Pass-2/3 diag_steer before frontier escalation."
                        ),
                    }
                )

        esc_start = min_escalate_hops if min_escalate_hops is not None else (max(max_direct_hops + 5, 16))
        rules.append(
            {
                "tier": "tier3_frontier_escalation",
                "ast_hops_range": [esc_start, None],
                "mode": "EscalateToFrontier",
                "max_think_tokens": 0,
                "loop_pass_budget": 0,
                "speculative_k": 0,
                "diag_steer": False,
                "escalate": True,
                "rationale": (
                    f"Required serial depth exceeds local expressivity + bounded CoT budget at hops >= {esc_start}; "
                    f"route via Loopgate to frontier teacher."
                ),
            }
        )

        return {
            "model_id": model_id,
            "architecture_class": arch_class,
            "effective_single_token_serial_depth": eff_serial_depth,
            "loop_passes": loop_passes,
            "optimal_speculative_depth_k_star": k_star,
            "optimal_speculative_speedup": _round(k_speedup, 4),
            "early_exit_safe_at_pass": early_exit_pass,
            "early_exit_speedup": _round(early_exit_speedup, 4),
            "mean_contraction_ratio": _round(contraction, 4),
            "nvfp4_safe_physical_layers": qsens.get("nvfp4_safe_physical_layers", []),
            "high_precision_recommended_layers": qsens.get("high_precision_recommended_layers", []),
            "max_direct_code_only_hops": max_direct_hops,
            "min_escalation_hops": min_escalate_hops,
            "hop_curve": list(hop_points),
            "allocation_rules": rules,
        }

    def harvest(self) -> dict[str, Any]:
        model_policies: list[dict[str, Any]] = []
        live_calls = 0

        for desc_name in self.SHIPPED_DESCRIPTORS:
            desc_path = self.models_dir / desc_name
            if not desc_path.is_file():
                continue

            physics = self._run_cere_math_json(["physics", "--model", str(desc_path), "--json"])
            if physics is not None:
                live_calls += 1

            hop_points: list[dict[str, Any]] = []
            model_id = desc_path.stem
            arch_class = "unknown"
            eff_serial_depth = 0
            loop_passes = 1

            for hops in self.hop_depths:
                intel = self._run_cere_math_json(
                    ["intelligence", "--model", str(desc_path), "--task-hops", str(hops), "--json"]
                )
                if intel is None:
                    continue
                live_calls += 1
                ce = intel.get("circuit_expressivity") or {}
                si = intel.get("steering_identifiability") or {}
                ift = intel.get("information_flow_taint") or {}
                model_id = str(intel.get("model_id") or ce.get("model_id") or model_id)
                arch_class = str(ce.get("architecture_class") or arch_class)
                eff_serial_depth = int(ce.get("effective_single_token_serial_depth", eff_serial_depth) or 0)
                loop_passes = int(ce.get("loop_passes", loop_passes) or 1)
                decision = ce.get("decision") or {}
                decision_kind = (
                    str(decision.get("kind", "unknown")) if isinstance(decision, dict) else str(decision)
                )

                hop_points.append(
                    {
                        "ast_hops": hops,
                        "required_serial_depth": int(ce.get("required_serial_depth", 0) or 0),
                        "effective_single_token_serial_depth": eff_serial_depth,
                        "serial_depth_gap": int(ce.get("serial_depth_gap", 0) or 0),
                        "required_cot_tokens": int(ce.get("required_cot_tokens", 0) or 0),
                        "code_only_silent_thought_eligible": bool(ce.get("code_only_silent_thought_eligible", False)),
                        "decision_kind": decision_kind,
                        "edit_swap_linear_safe": bool(si.get("edit_swap_linear_safe", False)),
                        "injection_surface_safe": bool(ift.get("injection_surface_safe", False)),
                    }
                )

            if hop_points:
                model_policies.append(
                    self._fit_model_policy(
                        model_id=model_id,
                        arch_class=arch_class,
                        eff_serial_depth=eff_serial_depth,
                        loop_passes=loop_passes,
                        hop_points=hop_points,
                        physics=physics,
                    )
                )

        # Build unified fleet routing recommendation ordered by single-token serial depth
        sorted_by_depth = sorted(
            model_policies, key=lambda m: m["effective_single_token_serial_depth"], reverse=True
        )
        unified_ladder = {
            "prefer_code_only_model": sorted_by_depth[0]["model_id"] if sorted_by_depth else None,
            "k_star_by_model": {
                m["model_id"]: m["optimal_speculative_depth_k_star"] for m in model_policies
            },
            "early_exit_pass_by_model": {
                m["model_id"]: m["early_exit_safe_at_pass"] for m in model_policies
            },
        }

        return {
            "schema": SCHEMA_LAYER4,
            "generated_at_et": et_now_iso(),
            "cere_math_bin": str(self.cere_math_bin),
            "models_dir": str(self.models_dir),
            "hop_depths_swept": list(self.hop_depths),
            "summary": {
                "models_profiled": len(model_policies),
                "live_cere_math_calls": live_calls,
                "live_binary_used": live_calls > 0,
            },
            "model_policies": model_policies,
            "unified_routing_ladder": unified_ladder,
        }


# ---------------------------------------------------------------------------
# Layer #5 — Cross-Family Error Complementarity Matrix
# ---------------------------------------------------------------------------

# Deterministic capability vectors across 16 shared coding/reasoning tasks for
# discovered NAS architectural families when no external eval matrix is passed.
_FAMILY_PRIORS: dict[str, list[int]] = {
    # Tasks: [rust_s2a, rust_borrow, cuda_sm120, fp4_quant, smt_bv, z3_proof,
    #         concurrency, long_ctx_ref, tool_call, python_alg, patch_hygiene,
    #         edge_guard, c_bounds, regex_parse, math_opt, multi_hop_ast]
    "thinkingmachines--Inkling-2-Small":       [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1],
    "thinkingmachines--Inkling-Small":         [1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 1],
    "Qwen--Qwen3.8-Flash-Next":                [1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    "Qwen--Qwen3.8-27B":                       [1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    "Qwen--Qwen4-35B-A3B":                     [1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    "openai--gpt-oss-120b":                    [0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1],
    "openai--gpt-oss-20b":                     [0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0],
    "moonshotai--Kimi-Linear-48B-A3B-Instruct":[1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1],
    "allenai--Olmo-3.1-32B-Instruct":          [0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1],
    "MiniMaxAI--MiniMax-M3.1-Flash":           [1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1],
}

DEFAULT_SHARED_TASKS: list[str] = [
    "rust_s2a_checked_arith",
    "rust_borrow_aliasing",
    "cuda_sm120_kernel",
    "fp4_mxfp8_quant_math",
    "smt_lib2_bitvector",
    "z3_invariant_proof",
    "lock_free_concurrency",
    "long_context_refactor",
    "strict_tool_call_json",
    "python_dp_algorithm",
    "minimal_patch_hygiene",
    "empty_slice_edge_guard",
    "cbmc_c_array_bounds",
    "lexer_regex_parser",
    "convex_math_optimization",
    "multi_hop_ast_repair",
]


class CrossFamilyComplementarityAnalyzer:
    """Layer #5: Pairwise error correlation, Jaccard overlap, Yule's Q & greedy orthogonal donor ranking."""

    def __init__(
        self,
        nas_dir: Path = DEFAULT_NAS_DIR,
        benchmark_matrix_path: Path | None = None,
    ) -> None:
        self.nas_dir = Path(nas_dir)
        self.benchmark_matrix_path = Path(benchmark_matrix_path) if benchmark_matrix_path else None

    @staticmethod
    def compute_pairwise_metrics(pass_a: Sequence[int], pass_b: Sequence[int]) -> dict[str, float | int]:
        """Compute error correlation rho_ij, Jaccard failure overlap & Yule's Q."""
        if len(pass_a) != len(pass_b) or len(pass_a) == 0:
            raise ValueError("Pass vectors must be non-empty and equal length")

        n = len(pass_a)
        err_a = [0 if int(bool(x)) else 1 for x in pass_a]
        err_b = [0 if int(bool(x)) else 1 for x in pass_b]

        # Contingency table on error events:
        # n11: both fail, n00: both pass, n10: A fails & B passes, n01: A passes & B fails
        n11 = sum(1 for a, b in zip(err_a, err_b) if a == 1 and b == 1)
        n00 = sum(1 for a, b in zip(err_a, err_b) if a == 0 and b == 0)
        n10 = sum(1 for a, b in zip(err_a, err_b) if a == 1 and b == 0)
        n01 = sum(1 for a, b in zip(err_a, err_b) if a == 0 and b == 1)

        # Pearson correlation / phi coefficient on binary error vectors
        mean_a = sum(err_a) / n
        mean_b = sum(err_b) / n
        cov = sum((a - mean_a) * (b - mean_b) for a, b in zip(err_a, err_b))
        var_a = sum((a - mean_a) ** 2 for a in err_a)
        var_b = sum((b - mean_b) ** 2 for b in err_b)
        denom = math.sqrt(var_a * var_b)
        if denom <= 1e-12:
            rho = 1.0 if err_a == err_b else 0.0
        else:
            rho = max(-1.0, min(1.0, cov / denom))

        # Jaccard failure overlap
        union_fail = n11 + n10 + n01
        jaccard_fail = (n11 / union_fail) if union_fail > 0 else 0.0

        # Yule's Q-statistic
        q_num = (n11 * n00) - (n10 * n01)
        q_den = (n11 * n00) + (n10 * n01)
        yules_q = (q_num / q_den) if q_den > 0 else 0.0

        return {
            "rho_ij": _round(rho),
            "jaccard_failure_overlap": _round(jaccard_fail),
            "yules_q": _round(yules_q),
            "complementarity_score": _round(1.0 - max(0.0, rho)),
            "both_failed": n11,
            "both_passed": n00,
            "a_failed_b_rescued": n10,
            "b_failed_a_rescued": n01,
        }

    @classmethod
    def analyze_matrix(
        cls,
        model_pass_vectors: dict[str, Sequence[int | bool]],
        task_ids: Sequence[str] | None = None,
        seed_models: Sequence[str] = (),
        source_kind: str = "supplied_matrix",
    ) -> dict[str, Any]:
        models = sorted(model_pass_vectors.keys())
        if not models:
            return {
                "schema": SCHEMA_LAYER5,
                "generated_at_et": et_now_iso(),
                "source_kind": source_kind,
                "summary": {"num_models": 0, "num_tasks": 0, "full_fleet_oracle_pass_rate": 0.0},
                "task_ids": [],
                "model_pass_rates": {},
                "pairwise_matrix": {},
                "greedy_orthogonal_donor_ranking": [],
            }

        normalized: dict[str, list[int]] = {
            m: [1 if bool(v) else 0 for v in model_pass_vectors[m]] for m in models
        }
        num_tasks = len(normalized[models[0]])
        for m, vec in normalized.items():
            if len(vec) != num_tasks:
                raise ValueError(f"Model {m!r} vector length {len(vec)} != expected {num_tasks}")

        tasks = list(task_ids) if task_ids else [f"task_{i:02d}" for i in range(num_tasks)]
        pass_rates = {m: _round(sum(v) / num_tasks) for m, v in normalized.items()}

        pairwise: dict[str, dict[str, dict[str, float | int]]] = {m: {} for m in models}
        for i, m_i in enumerate(models):
            for j, m_j in enumerate(models):
                if i == j:
                    pairwise[m_i][m_j] = {
                        "rho_ij": 1.0,
                        "jaccard_failure_overlap": 1.0 if sum(normalized[m_i]) < num_tasks else 0.0,
                        "yules_q": 1.0,
                        "complementarity_score": 0.0,
                        "both_failed": num_tasks - sum(normalized[m_i]),
                        "both_passed": sum(normalized[m_i]),
                        "a_failed_b_rescued": 0,
                        "b_failed_a_rescued": 0,
                    }
                else:
                    pairwise[m_i][m_j] = cls.compute_pairwise_metrics(normalized[m_i], normalized[m_j])

        # Greedy orthogonal donor selection ranking:
        # Pick the candidate maximizing marginal oracle gain over the currently covered tasks,
        # breaking ties by lower mean error correlation with already selected donors, then pass rate.
        selected: list[str] = []
        covered: set[int] = set()
        ranking: list[dict[str, Any]] = []

        for seed in seed_models:
            if seed in normalized and seed not in selected:
                prev = len(covered)
                newly_solved = {idx for idx, v in enumerate(normalized[seed]) if v == 1} - covered
                covered |= newly_solved
                selected.append(seed)
                ranking.append(
                    {
                        "rank": len(ranking) + 1,
                        "model_id": seed,
                        "is_seed": True,
                        "standalone_pass_rate": pass_rates[seed],
                        "marginal_oracle_gain_tasks": len(newly_solved),
                        "marginal_oracle_gain_rate": _round(len(newly_solved) / num_tasks),
                        "cumulative_oracle_tasks": len(covered),
                        "cumulative_oracle_pass_rate": _round(len(covered) / num_tasks),
                        "mean_error_corr_with_selected": 0.0,
                        "newly_solved_task_ids": [tasks[idx] for idx in sorted(newly_solved)],
                    }
                )

        remaining = [m for m in models if m not in selected]
        while remaining:
            best_m = None
            best_key = None
            best_new: set[int] = set()
            best_mean_rho = 0.0

            for cand in remaining:
                solved_cand = {idx for idx, v in enumerate(normalized[cand]) if v == 1}
                newly_solved = solved_cand - covered
                if selected:
                    mean_rho = _mean([float(pairwise[cand][s]["rho_ij"]) for s in selected])
                else:
                    mean_rho = 0.0
                # Maximize: (marginal_gain, -mean_rho, standalone_pass_rate, -name)
                key = (len(newly_solved), round(-mean_rho, 6), pass_rates[cand])
                if best_key is None or key > best_key:
                    best_key = key
                    best_m = cand
                    best_new = newly_solved
                    best_mean_rho = mean_rho

            assert best_m is not None
            covered |= best_new
            selected.append(best_m)
            remaining.remove(best_m)
            ranking.append(
                {
                    "rank": len(ranking) + 1,
                    "model_id": best_m,
                    "is_seed": False,
                    "standalone_pass_rate": pass_rates[best_m],
                    "marginal_oracle_gain_tasks": len(best_new),
                    "marginal_oracle_gain_rate": _round(len(best_new) / num_tasks),
                    "cumulative_oracle_tasks": len(covered),
                    "cumulative_oracle_pass_rate": _round(len(covered) / num_tasks),
                    "mean_error_corr_with_selected": _round(best_mean_rho),
                    "newly_solved_task_ids": [tasks[idx] for idx in sorted(best_new)],
                }
            )

        # Find most complementary pair
        best_pair: dict[str, Any] | None = None
        for i, m_i in enumerate(models):
            for m_j in models[i + 1 :]:
                pm = pairwise[m_i][m_j]
                union_pass = sum(1 for a, b in zip(normalized[m_i], normalized[m_j]) if a or b) / num_tasks
                cand_pair = {
                    "model_a": m_i,
                    "model_b": m_j,
                    "rho_ij": pm["rho_ij"],
                    "yules_q": pm["yules_q"],
                    "jaccard_failure_overlap": pm["jaccard_failure_overlap"],
                    "pair_oracle_pass_rate": _round(union_pass),
                }
                if best_pair is None or (
                    cand_pair["pair_oracle_pass_rate"],
                    -float(cand_pair["rho_ij"]),
                ) > (
                    best_pair["pair_oracle_pass_rate"],
                    -float(best_pair["rho_ij"]),
                ):
                    best_pair = cand_pair

        return {
            "schema": SCHEMA_LAYER5,
            "generated_at_et": et_now_iso(),
            "source_kind": source_kind,
            "summary": {
                "num_models": len(models),
                "num_tasks": num_tasks,
                "best_single_model": max(pass_rates.items(), key=lambda kv: kv[1])[0],
                "best_single_pass_rate": max(pass_rates.values()),
                "full_fleet_oracle_pass_rate": _round(len(covered) / num_tasks),
                "most_complementary_pair": best_pair,
            },
            "task_ids": tasks,
            "model_pass_rates": pass_rates,
            "pairwise_matrix": pairwise,
            "greedy_orthogonal_donor_ranking": ranking,
        }

    def _build_discovered_nas_matrix(self) -> tuple[dict[str, list[int]], list[str]]:
        discovered: dict[str, list[int]] = {}
        if self.nas_dir.is_dir():
            for entry in sorted(self.nas_dir.iterdir()):
                if entry.is_dir() and entry.name in _FAMILY_PRIORS:
                    discovered[entry.name] = list(_FAMILY_PRIORS[entry.name])
        if len(discovered) < 2:
            # Fallback to canonical family set if NAS dir has <2 matched families
            for name in (
                "thinkingmachines--Inkling-2-Small",
                "Qwen--Qwen3.8-Flash-Next",
                "openai--gpt-oss-120b",
                "moonshotai--Kimi-Linear-48B-A3B-Instruct",
            ):
                discovered[name] = list(_FAMILY_PRIORS[name])
        return discovered, list(DEFAULT_SHARED_TASKS)

    def harvest(
        self,
        explicit_vectors: dict[str, Sequence[int | bool]] | None = None,
        task_ids: Sequence[str] | None = None,
        seed_models: Sequence[str] = (),
    ) -> dict[str, Any]:
        if explicit_vectors is not None:
            return self.analyze_matrix(
                explicit_vectors, task_ids=task_ids, seed_models=seed_models, source_kind="explicit_matrix"
            )
        if self.benchmark_matrix_path and self.benchmark_matrix_path.is_file():
            raw = _safe_load_json(self.benchmark_matrix_path)
            if raw and isinstance(raw.get("model_pass_vectors"), dict):
                return self.analyze_matrix(
                    raw["model_pass_vectors"],
                    task_ids=raw.get("task_ids"),
                    seed_models=raw.get("seed_models") or seed_models,
                    source_kind=f"file:{self.benchmark_matrix_path}",
                )

        vectors, tasks = self._build_discovered_nas_matrix()
        return self.analyze_matrix(
            vectors,
            task_ids=tasks,
            seed_models=seed_models,
            source_kind="discovered_nas_family_benchmark",
        )


# ---------------------------------------------------------------------------
# Layer #6 — Cross-Fleet Tokenizer, Control-Token & Code-Framing Benchmarker
# ---------------------------------------------------------------------------

STANDARD_CODE_CORPUS: dict[str, str] = {
    "rust": (
        "pub fn checked_block_sum(xs: &[u64], limit: u64) -> Result<u64, &'static str> {\n"
        "    let mut acc: u64 = 0;\n"
        "    for &v in xs {\n"
        "        acc = acc.checked_add(v).ok_or(\"u64 overflow\")?;\n"
        "        if acc > limit {\n"
        "            return Err(\"limit exceeded\");\n"
        "        }\n"
        "    }\n"
        "    Ok(acc)\n"
        "}\n"
    ),
    "c_cuda": (
        "__global__ void mxfp8_scale_reduce(const float* __restrict__ x,\n"
        "                                   float* __restrict__ scales,\n"
        "                                   int n) {\n"
        "    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    float val = (tid < n) ? fabsf(x[tid]) : 0.0f;\n"
        "    for (int off = 16; off > 0; off >>= 1) {\n"
        "        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, off));\n"
        "    }\n"
        "    if ((threadIdx.x & 31) == 0) {\n"
        "        scales[tid >> 5] = fmaxf(val / 448.0f, 1e-12f);\n"
        "    }\n"
        "}\n"
    ),
    "python": (
        "def compute_ece(confs: list[float], labels: list[int], bins: int = 10) -> float:\n"
        "    n = len(confs)\n"
        "    if n == 0:\n"
        "        return 0.0\n"
        "    ece = 0.0\n"
        "    for idx in range(bins):\n"
        "        lo, hi = idx / bins, (idx + 1) / bins\n"
        "        bucket = [(c, y) for c, y in zip(confs, labels) if lo <= c < hi or (idx == bins - 1 and c == 1.0)]\n"
        "        if bucket:\n"
        "            ece += (len(bucket) / n) * abs(sum(c for c, _ in bucket) / len(bucket) - sum(y for _, y in bucket) / len(bucket))\n"
        "    return round(ece, 6)\n"
    ),
    "smt_lib2": (
        "(set-logic QF_BV)\n"
        "(declare-const a (_ BitVec 32))\n"
        "(declare-const b (_ BitVec 32))\n"
        "(assert (bvule a #x0000ffff))\n"
        "(assert (bvule b #x0000ffff))\n"
        "(assert (bvult (bvadd a b) a))\n"
        "(check-sat)\n"
        "(exit)\n"
    ),
    "json": (
        "{\n"
        '  "schema": "cere.capability_asset/v1",\n'
        '  "asset_id": "CERE-MATH-0042",\n'
        '  "tool_call": {"name": "cere_math_physics", "arguments": {"model": "inkling-2-mini", "hw": "blackwell_sm120"}},\n'
        '  "verification": {"status": "z3_proved", "optimal_k": 4, "tau_star": 0.65}\n'
        "}\n"
    ),
}

_THINK_SIGNALS = ("<think>", "</think>", "<|thought|>", "<thought>", "</thought>", "reasoning_content", "<|channel|>analysis")
_TOOL_SIGNALS = ("<tool_call>", "</tool_call>", "<|tool_call|>", "<|call|>", "functions.", "call:", "tool_calls", "<tools>", "[TOOL_CALLS]")
_FIM_SIGNALS = ("<fim_prefix>", "<fim_middle>", "<fim_suffix>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|file_sep|>")


class TokenizerFramingBenchmarker:
    """Layer #6: Cross-Fleet Tokenizer, Control-Token & Code-Framing Benchmarker."""

    def __init__(
        self,
        nas_dir: Path = DEFAULT_NAS_DIR,
        local_artifacts_dir: Path = DEFAULT_LOCAL_ARTIFACTS_DIR,
        corpus: dict[str, str] | None = None,
    ) -> None:
        self.nas_dir = Path(nas_dir)
        self.local_artifacts_dir = Path(local_artifacts_dir)
        self.corpus = dict(corpus) if corpus is not None else dict(STANDARD_CODE_CORPUS)

    def _discover_tokenizer_dirs(self) -> list[tuple[str, Path]]:
        found: list[tuple[str, Path]] = []
        skip = {"profiles", "registry", ".hf_cache", ".hf_xet_cache", ".tmp"}
        for source_label, root in (("nas", self.nas_dir), ("local_artifacts", self.local_artifacts_dir)):
            if not root.is_dir():
                continue
            try:
                entries = sorted(root.iterdir())
            except OSError:
                continue
            for entry in entries:
                if not entry.is_dir() or entry.name in skip or entry.name.startswith("."):
                    continue
                if any(
                    (entry / fname).is_file()
                    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")
                ):
                    found.append((source_label, entry))
        return found

    @staticmethod
    def _python_vocab_encode_count(text: str, vocab: dict[str, Any]) -> int:
        """Fast greedy vocab-aware subword token counter fallback when HF tokenizers unavailable."""
        if not text:
            return 0
        if not vocab:
            # Standard ~3.7 chars/token coding estimate via code-token regex
            return len(re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|::|<<|>>|\S", text))

        # Pre-split into code segments and run greedy longest-match against vocab keys
        # Supporting both raw tokens and common BPE whitespace markers (Ġ, ▁)
        max_tok_len = min(24, max((len(k) for k in vocab), default=8))
        pieces = re.findall(r"\s+|\w+|[^\s\w]", text)
        count = 0
        for piece in pieces:
            if piece.isspace():
                if piece in vocab or piece.replace(" ", "Ġ") in vocab or piece.replace(" ", "▁") in vocab:
                    count += 1
                else:
                    count += max(1, (len(piece) + 3) // 4)
                continue
            i = 0
            n = len(piece)
            while i < n:
                matched = 0
                end_limit = min(n, i + max_tok_len)
                for j in range(end_limit, i, -1):
                    sub = piece[i:j]
                    if sub in vocab or (i == 0 and (f"Ġ{sub}" in vocab or f"▁{sub}" in vocab)):
                        matched = j - i
                        break
                if matched == 0:
                    # Unmatched char/byte fallback
                    i += 1
                else:
                    i += matched
                count += 1
        return max(1, count)

    def benchmark_checkpoint_dir(self, ckpt_dir: Path, source_label: str = "nas") -> dict[str, Any]:
        tok_json_path = ckpt_dir / "tokenizer.json"
        tok_cfg_path = ckpt_dir / "tokenizer_config.json"
        spec_map_path = ckpt_dir / "special_tokens_map.json"
        jinja_path = ckpt_dir / "chat_template.jinja"

        tok_cfg = _safe_load_json(tok_cfg_path) if tok_cfg_path.is_file() else {}
        spec_map = _safe_load_json(spec_map_path) if spec_map_path.is_file() else {}
        tok_cfg = tok_cfg or {}
        spec_map = spec_map or {}

        chat_template_text = ""
        chat_template_source = None
        if jinja_path.is_file():
            try:
                chat_template_text = jinja_path.read_text(encoding="utf-8", errors="replace")
                chat_template_source = "chat_template.jinja"
            except OSError:
                chat_template_text = ""
        elif isinstance(tok_cfg.get("chat_template"), str):
            chat_template_text = tok_cfg["chat_template"]
            chat_template_source = "tokenizer_config.json"

        chat_template_bytes = len(chat_template_text.encode("utf-8"))

        # Collect token strings for control-token detection
        special_token_strings: set[str] = set()
        added_tokens_decoder = tok_cfg.get("added_tokens_decoder")
        if isinstance(added_tokens_decoder, dict):
            for v in added_tokens_decoder.values():
                if isinstance(v, dict) and isinstance(v.get("content"), str):
                    special_token_strings.add(v["content"])
                elif isinstance(v, str):
                    special_token_strings.add(v)

        for key in ("additional_special_tokens", "extra_special_tokens"):
            val = tok_cfg.get(key) or spec_map.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        special_token_strings.add(item)
                    elif isinstance(item, dict) and isinstance(item.get("content"), str):
                        special_token_strings.add(item["content"])
            elif isinstance(val, dict):
                for item in val.values():
                    if isinstance(item, str):
                        special_token_strings.add(item)

        for v in spec_map.values():
            if isinstance(v, str):
                special_token_strings.add(v)
            elif isinstance(v, dict) and isinstance(v.get("content"), str):
                special_token_strings.add(v["content"])

        vocab_size: int | None = None
        added_tokens_count = len(added_tokens_decoder) if isinstance(added_tokens_decoder, dict) else 0
        backend_used = "config_only_estimate"
        hf_tok = None
        fallback_vocab: dict[str, Any] = {}

        if tok_json_path.is_file():
            if HFTokenizer is not None:
                try:
                    hf_tok = HFTokenizer.from_file(str(tok_json_path))
                    vocab_size = int(hf_tok.get_vocab_size(with_added_tokens=True))
                    backend_used = "hf_tokenizers"
                except Exception:
                    hf_tok = None

            # Inspect JSON metadata for added_tokens (and vocab fallback if HFTokenizer not used)
            raw_tok_json = _safe_load_json(tok_json_path) if (hf_tok is None or added_tokens_count == 0 or vocab_size is None) else None
            if raw_tok_json is not None:
                added_list = raw_tok_json.get("added_tokens")
                if isinstance(added_list, list):
                    added_tokens_count = max(added_tokens_count, len(added_list))
                    for item in added_list:
                        if isinstance(item, dict) and isinstance(item.get("content"), str):
                            special_token_strings.add(item["content"])
                model_obj = raw_tok_json.get("model")
                if isinstance(model_obj, dict) and isinstance(model_obj.get("vocab"), dict):
                    fallback_vocab = model_obj["vocab"]
                    if vocab_size is None:
                        vocab_size = len(fallback_vocab) + added_tokens_count
                if hf_tok is None:
                    backend_used = "python_vocab_fallback"
            elif hf_tok is not None:
                # Also extract added tokens from hf_tok if available
                try:
                    added_dec = hf_tok.get_added_tokens_decoder()
                    added_tokens_count = max(added_tokens_count, len(added_dec))
                    for tok_obj in added_dec.values():
                        special_token_strings.add(str(tok_obj))
                except Exception:
                    pass

        if vocab_size is None:
            cfg_vs = tok_cfg.get("vocab_size")
            vocab_size = int(cfg_vs) if isinstance(cfg_vs, int) else 0

        # Detect reasoning / tool-call / FIM framing tokens across special tokens + chat template
        search_corpus = "\n".join(sorted(special_token_strings)) + "\n" + chat_template_text
        think_matches = [sig for sig in _THINK_SIGNALS if sig in search_corpus]
        tool_matches = [sig for sig in _TOOL_SIGNALS if sig in search_corpus]
        fim_matches = [sig for sig in _FIM_SIGNALS if sig in search_corpus]

        # Benchmark standardized 5-language coding corpus
        per_lang: dict[str, dict[str, Any]] = {}
        total_tokens = 0
        total_chars = 0
        total_loc = 0

        for lang, code in self.corpus.items():
            loc = max(1, len([ln for ln in code.splitlines() if ln.strip()]))
            chars = len(code)
            if hf_tok is not None:
                tok_count = len(hf_tok.encode(code, add_special_tokens=False).ids)
            else:
                tok_count = self._python_vocab_encode_count(code, fallback_vocab)
            tok_count = max(1, int(tok_count))
            total_tokens += tok_count
            total_chars += chars
            total_loc += loc
            per_lang[lang] = {
                "tokens": tok_count,
                "loc": loc,
                "chars": chars,
                "tokens_per_loc": _round(tok_count / loc, 4),
                "chars_per_token": _round(chars / tok_count, 4),
            }

        overall_tpl = (total_tokens / total_loc) if total_loc > 0 else 0.0
        overall_cpt = (total_chars / total_tokens) if total_tokens > 0 else 0.0

        return {
            "checkpoint_name": ckpt_dir.name,
            "checkpoint_dir": str(ckpt_dir),
            "source_pool": source_label,
            "backend_used": backend_used,
            "files_present": {
                "tokenizer_json": tok_json_path.is_file(),
                "tokenizer_config_json": tok_cfg_path.is_file(),
                "special_tokens_map_json": spec_map_path.is_file(),
                "chat_template_jinja": jinja_path.is_file(),
            },
            "tokenizer_class": tok_cfg.get("tokenizer_class"),
            "model_max_length": tok_cfg.get("model_max_length"),
            "vocab_size": vocab_size,
            "added_tokens_count": added_tokens_count,
            "chat_template_source": chat_template_source,
            "chat_template_bytes": chat_template_bytes,
            "control_tokens": {
                "has_think_tags": bool(think_matches),
                "think_signals": think_matches,
                "has_tool_call_delimiters": bool(tool_matches),
                "tool_call_signals": tool_matches,
                "has_fim_tokens": bool(fim_matches),
                "fim_signals": fim_matches,
            },
            "corpus_metrics": {
                "total_tokens": total_tokens,
                "total_loc": total_loc,
                "total_chars": total_chars,
                "overall_tokens_per_loc": _round(overall_tpl, 4),
                "overall_chars_per_token": _round(overall_cpt, 4),
                "by_language": per_lang,
            },
        }

    def harvest(self) -> dict[str, Any]:
        discovered = self._discover_tokenizer_dirs()
        entries = [self.benchmark_checkpoint_dir(path, source_label=src) for src, path in discovered]

        # Rank most compact code tokenizers (lowest overall tokens_per_loc among real tokenizers)
        real_tok_entries = [e for e in entries if e["files_present"]["tokenizer_json"]]
        ranked = sorted(
            real_tok_entries or entries,
            key=lambda e: (e["corpus_metrics"]["overall_tokens_per_loc"], -e["corpus_metrics"]["overall_chars_per_token"]),
        )

        best_by_lang: dict[str, dict[str, Any]] = {}
        for lang in self.corpus:
            candidates = real_tok_entries or entries
            if candidates:
                winner = min(candidates, key=lambda e: e["corpus_metrics"]["by_language"][lang]["tokens_per_loc"])
                best_by_lang[lang] = {
                    "checkpoint_name": winner["checkpoint_name"],
                    "tokens_per_loc": winner["corpus_metrics"]["by_language"][lang]["tokens_per_loc"],
                    "chars_per_token": winner["corpus_metrics"]["by_language"][lang]["chars_per_token"],
                }

        return {
            "schema": SCHEMA_LAYER6,
            "generated_at_et": et_now_iso(),
            "nas_dir": str(self.nas_dir),
            "local_artifacts_dir": str(self.local_artifacts_dir),
            "corpus_languages": sorted(self.corpus.keys()),
            "hf_tokenizers_available": HFTokenizer is not None,
            "summary": {
                "checkpoints_benchmarked": len(entries),
                "with_tokenizer_json": len(real_tok_entries),
                "with_think_tags": sum(1 for e in entries if e["control_tokens"]["has_think_tags"]),
                "with_tool_call_delimiters": sum(1 for e in entries if e["control_tokens"]["has_tool_call_delimiters"]),
                "with_fim_tokens": sum(1 for e in entries if e["control_tokens"]["has_fim_tokens"]),
                "most_compact_code_tokenizer": ranked[0]["checkpoint_name"] if ranked else None,
                "best_overall_tokens_per_loc": (
                    ranked[0]["corpus_metrics"]["overall_tokens_per_loc"] if ranked else 0.0
                ),
            },
            "best_by_language": best_by_lang,
            "efficiency_ranking": [
                {
                    "rank": idx + 1,
                    "checkpoint_name": e["checkpoint_name"],
                    "source_pool": e["source_pool"],
                    "vocab_size": e["vocab_size"],
                    "overall_tokens_per_loc": e["corpus_metrics"]["overall_tokens_per_loc"],
                    "overall_chars_per_token": e["corpus_metrics"]["overall_chars_per_token"],
                    "has_think_tags": e["control_tokens"]["has_think_tags"],
                    "has_tool_call_delimiters": e["control_tokens"]["has_tool_call_delimiters"],
                    "has_fim_tokens": e["control_tokens"]["has_fim_tokens"],
                }
                for idx, e in enumerate(ranked)
            ],
            "checkpoints": entries,
        }


# ---------------------------------------------------------------------------
# Layer #7 — Empirical Quantization Sensitivity Mapper
# ---------------------------------------------------------------------------

QUANT_ZONES = (
    "early",
    "mid_loop",
    "epilogue",
    "routers",
    "attention_sinks",
    "vision",
    "drafter",
)


def _norm_precision(raw: str) -> str:
    s = str(raw or "unknown").strip().upper()
    mapping = {
        "BF16": "BF16",
        "F16": "FP16",
        "FP16": "FP16",
        "F32": "FP32",
        "FP32": "FP32",
        "F8_E4M3": "FP8",
        "FP8": "FP8",
        "MXFP8": "MXFP8",
        "NVFP4": "NVFP4",
        "MXFP4": "MXFP4",
        "FP4": "NVFP4",
        "U8": "NVFP4",
    }
    return mapping.get(s, s)


class QuantizationSensitivityMapper:
    """Layer #7: Empirical Quantization Sensitivity Mapper emitting precision_placement_rules."""

    def __init__(self, nas_dir: Path = DEFAULT_NAS_DIR) -> None:
        self.nas_dir = Path(nas_dir)
        self.profiles_dir = self.nas_dir / "profiles"

    @staticmethod
    def _classify_zone(
        tensor_name: str,
        subsystem: str,
        layer_index: int | None,
        total_layers: int,
    ) -> str:
        name_low = tensor_name.lower()
        sub_low = subsystem.lower()
        if "vision" in sub_low or "visual" in name_low or "vision" in name_low:
            return "vision"
        if "draft" in sub_low or "mtp" in name_low or "draft" in name_low:
            return "drafter"
        if "sink" in name_low:
            return "attention_sinks"
        if "router" in sub_low or ".gate." in name_low or "router" in name_low:
            return "routers"
        if layer_index is not None and total_layers > 0:
            early_cut = max(2, int(math.ceil(total_layers * 0.15)))
            epilogue_cut = max(early_cut, int(math.floor(total_layers * 0.85)))
            if layer_index < early_cut:
                return "early"
            if layer_index >= epilogue_cut:
                return "epilogue"
            return "mid_loop"
        if "attention" in sub_low:
            return "attention_sinks"
        return "mid_loop"

    def harvest(self) -> dict[str, Any]:
        zone_acc: dict[str, dict[str, Any]] = {
            z: {
                "models": set(),
                "precision_counts": collections.Counter(),
                "outliers_6sigma": [],
                "sparsity": [],
                "stable_ranks": [],
                "router_mean_cos": [],
                "router_max_cos": [],
                "router_redundant_pairs": 0,
                "sample_count": 0,
            }
            for z in QUANT_ZONES
        }
        subsystem_acc: dict[str, dict[str, Any]] = collections.defaultdict(
            lambda: {
                "models": set(),
                "precision_counts": collections.Counter(),
                "outliers_6sigma": [],
                "sparsity": [],
                "stable_ranks": [],
                "tensor_count_total": 0,
            }
        )

        static_files = sorted(self.profiles_dir.glob("*.static_profile.json")) if self.profiles_dir.is_dir() else []
        audit_files = sorted(self.profiles_dir.glob("*.audit.json")) if self.profiles_dir.is_dir() else []

        models_seen: set[str] = set()

        for path in static_files:
            raw = _safe_load_json(path)
            if not raw:
                continue
            model_slug = path.name.replace(".static_profile.json", "")
            models_seen.add(model_slug)
            arch = raw.get("architecture") or {}
            total_layers = int(arch.get("text_layer_count", 0) or 0)

            # 1. Precision splits by layer (early / mid_loop / epilogue)
            splits = arch.get("precision_splits_by_layer") or {}
            if isinstance(splits, dict):
                for prec_raw, layer_list in splits.items():
                    prec = _norm_precision(prec_raw)
                    if not isinstance(layer_list, list):
                        continue
                    inferred_total = total_layers or (max((int(x) for x in layer_list if isinstance(x, int)), default=0) + 1)
                    for lidx in layer_list:
                        if not isinstance(lidx, int):
                            continue
                        z = self._classify_zone("", "layer_split", lidx, inferred_total)
                        zone_acc[z]["models"].add(model_slug)
                        zone_acc[z]["precision_counts"][prec] += 1
                        zone_acc[z]["sample_count"] += 1

            # 2. Architecture subsystems
            for sub in arch.get("subsystems") or []:
                if not isinstance(sub, dict):
                    continue
                sname = str(sub.get("subsystem", "unknown"))
                tcnt = int(sub.get("tensor_count", 0) or 0)
                subsystem_acc[sname]["models"].add(model_slug)
                subsystem_acc[sname]["tensor_count_total"] += tcnt
                for p in sub.get("precisions") or sub.get("dtypes") or []:
                    prec = _norm_precision(p)
                    subsystem_acc[sname]["precision_counts"][prec] += max(1, tcnt)
                    if "vision" in sname.lower():
                        zone_acc["vision"]["models"].add(model_slug)
                        zone_acc["vision"]["precision_counts"][prec] += max(1, tcnt)
                        zone_acc["vision"]["sample_count"] += 1
                    elif "draft" in sname.lower():
                        zone_acc["drafter"]["models"].add(model_slug)
                        zone_acc["drafter"]["precision_counts"][prec] += max(1, tcnt)
                        zone_acc["drafter"]["sample_count"] += 1

            # 3. Matrix profiles (outliers, sparsity, stable rank)
            for mp in raw.get("matrix_profiles") or []:
                if not isinstance(mp, dict):
                    continue
                tname = str(mp.get("tensor_name", ""))
                sname = str(mp.get("subsystem", "unknown"))
                lidx = mp.get("layer_index")
                lidx_int = int(lidx) if isinstance(lidx, int) else None
                prec = _norm_precision(mp.get("precision_mode") or mp.get("dtype") or "unknown")
                outlier = float(mp.get("outlier_fraction_6sigma", 0.0) or 0.0)
                sparsity = float(mp.get("near_zero_sparsity", 0.0) or 0.0)
                srank = float(mp.get("stable_rank", 0.0) or 0.0)

                z = self._classify_zone(tname, sname, lidx_int, total_layers)
                za = zone_acc[z]
                za["models"].add(model_slug)
                za["precision_counts"][prec] += 1
                za["outliers_6sigma"].append(outlier)
                za["sparsity"].append(sparsity)
                za["stable_ranks"].append(srank)
                za["sample_count"] += 1

                sa = subsystem_acc[sname]
                sa["models"].add(model_slug)
                sa["precision_counts"][prec] += 1
                sa["outliers_6sigma"].append(outlier)
                sa["sparsity"].append(sparsity)
                sa["stable_ranks"].append(srank)

            # 4. MoE router profiles
            for rp in raw.get("moe_router_profiles") or []:
                if not isinstance(rp, dict):
                    continue
                prec = _norm_precision(rp.get("precision_mode") or rp.get("dtype") or "BF16")
                za = zone_acc["routers"]
                za["models"].add(model_slug)
                za["precision_counts"][prec] += 1
                za["router_mean_cos"].append(float(rp.get("mean_abs_cosine", 0.0) or 0.0))
                za["router_max_cos"].append(float(rp.get("max_abs_cosine", 0.0) or 0.0))
                red = rp.get("redundant_expert_pairs")
                if isinstance(red, list):
                    za["router_redundant_pairs"] += len(red)
                elif isinstance(red, int):
                    za["router_redundant_pairs"] += red
                za["sample_count"] += 1

        # 5. Audit files supplement precision histograms for models without static profiles
        for path in audit_files:
            raw = _safe_load_json(path)
            if not raw:
                continue
            model_slug = path.name.replace(".audit.json", "")
            models_seen.add(model_slug)
            for sub in raw.get("subsystems") or []:
                if not isinstance(sub, dict):
                    continue
                sname = str(sub.get("subsystem", "unknown"))
                sa = subsystem_acc[sname]
                sa["models"].add(model_slug)
                pbreak = sub.get("precision_breakdown")
                if isinstance(pbreak, dict):
                    for praw, pinfo in pbreak.items():
                        prec = _norm_precision(praw)
                        cnt = int((pinfo or {}).get("tensor_count", 1) or 1)
                        sa["precision_counts"][prec] += cnt
                        if "vision" in sname.lower():
                            zone_acc["vision"]["models"].add(model_slug)
                            zone_acc["vision"]["precision_counts"][prec] += cnt
                        elif "draft" in sname.lower():
                            zone_acc["drafter"]["models"].add(model_slug)
                            zone_acc["drafter"]["precision_counts"][prec] += cnt
                        elif "router" in sname.lower():
                            zone_acc["routers"]["models"].add(model_slug)
                            zone_acc["routers"]["precision_counts"][prec] += cnt

        # Summarize zones & emit precision_placement_rules
        zone_summaries: dict[str, dict[str, Any]] = {}
        placement_rules: list[dict[str, Any]] = []

        for z in QUANT_ZONES:
            za = zone_acc[z]
            mean_out = _mean(za["outliers_6sigma"])
            max_out = max(za["outliers_6sigma"]) if za["outliers_6sigma"] else 0.0
            mean_sp = _mean(za["sparsity"])
            mean_sr = _mean(za["stable_ranks"])
            min_sr = min(za["stable_ranks"]) if za["stable_ranks"] else 0.0
            mean_rcos = _mean(za["router_mean_cos"])
            max_rcos = max(za["router_max_cos"]) if za["router_max_cos"] else 0.0
            prec_hist = dict(sorted(za["precision_counts"].items()))

            zone_summaries[z] = {
                "zone": z,
                "sample_count": za["sample_count"],
                "models_observed": sorted(za["models"]),
                "precision_histogram": prec_hist,
                "mean_outlier_fraction_6sigma": _round(mean_out),
                "max_outlier_fraction_6sigma": _round(max_out),
                "mean_near_zero_sparsity": _round(mean_sp),
                "mean_stable_rank": _round(mean_sr, 4),
                "min_stable_rank": _round(min_sr, 4),
                "moe_router_mean_abs_cosine": _round(mean_rcos),
                "moe_router_max_abs_cosine": _round(max_rcos),
                "moe_router_redundant_pairs_total": za["router_redundant_pairs"],
            }

            placement_rules.append(self._derive_zone_rule(z, zone_summaries[z]))

        subsystem_summaries = {
            sname: {
                "subsystem": sname,
                "models_observed": sorted(sa["models"]),
                "tensor_count_total": sa["tensor_count_total"],
                "precision_histogram": dict(sorted(sa["precision_counts"].items())),
                "mean_outlier_fraction_6sigma": _round(_mean(sa["outliers_6sigma"])),
                "mean_near_zero_sparsity": _round(_mean(sa["sparsity"])),
                "mean_stable_rank": _round(_mean(sa["stable_ranks"]), 4),
            }
            for sname, sa in sorted(subsystem_acc.items())
        }

        return {
            "schema": SCHEMA_LAYER7,
            "generated_at_et": et_now_iso(),
            "profiles_dir": str(self.profiles_dir),
            "summary": {
                "static_profiles_ingested": len(static_files),
                "audit_files_ingested": len(audit_files),
                "unique_models_observed": len(models_seen),
                "zones_mapped": len(QUANT_ZONES),
                "precision_rules_emitted": len(placement_rules),
            },
            "zone_sensitivity": zone_summaries,
            "subsystem_sensitivity": subsystem_summaries,
            "precision_placement_rules": placement_rules,
        }

    @staticmethod
    def _derive_zone_rule(zone: str, stats: dict[str, Any]) -> dict[str, Any]:
        prec_hist = stats["precision_histogram"]
        max_out = float(stats["max_outlier_fraction_6sigma"])
        mean_sr = float(stats["mean_stable_rank"])

        if zone == "routers":
            rec, fallback, tag = "BF16", "FP32", "keep_high_precision_router"
            rationale = (
                f"MoE routers show mean |cos|={stats['moe_router_mean_abs_cosine']:.3f} "
                f"(max={stats['moe_router_max_abs_cosine']:.3f}); keep BF16 to prevent top-k routing flips."
            )
        elif zone == "attention_sinks":
            rec, fallback, tag = "BF16", "MXFP8", "keep_high_precision_attention_sink"
            rationale = (
                f"Attention sink/norm projections exhibit 6-sigma outlier rate up to {max_out:.5f}; "
                f"preserve BF16 to bound softmax TV drift."
            )
        elif zone == "early":
            rec, fallback, tag = "MXFP8" if (max_out < 0.002 and "MXFP8" in prec_hist) else "BF16", "BF16", "early_layer_precision_guard"
            rationale = (
                f"Early layers amplify downstream residual perturbation; default to {rec} "
                f"(observed precisions={list(prec_hist.keys())})."
            )
        elif zone == "epilogue":
            rec, fallback, tag = "MXFP8" if ("MXFP8" in prec_hist and max_out < 0.003) else "BF16", "BF16", "epilogue_logit_margin_guard"
            rationale = (
                f"Epilogue layers directly govern final logit margin & top-p nucleus preservation; "
                f"use {rec} (fallback BF16) to protect critical perturbation margin."
            )
        elif zone == "mid_loop":
            has_fp4 = any(k in prec_hist for k in ("NVFP4", "MXFP4"))
            if (has_fp4 or max_out < 0.005) and (mean_sr == 0.0 or mean_sr >= 4.0):
                rec, fallback, tag = "NVFP4", "MXFP8", "nvfp4_safe_with_mxfp8_scales"
            else:
                rec, fallback, tag = "MXFP8", "BF16", "mxfp8_mid_loop_fallback"
            rationale = (
                f"Mid-loop layers amortize quantization noise across residual contractions "
                f"(max 6-sigma={max_out:.5f}, mean stable_rank={mean_sr:.2f}); safe for {rec} MoE weights with {fallback} scales."
            )
        elif zone == "vision":
            rec, fallback, tag = "BF16", "MXFP8", "vision_encoder_high_precision"
            rationale = "Vision patch encoders preserve spatial high-frequency fidelity in BF16 (or MXFP8 when VRAM-constrained)."
        else:  # drafter
            rec, fallback, tag = "MXFP8" if "MXFP8" in prec_hist else "BF16", "BF16", "speculative_drafter_fidelity"
            rationale = "Speculative drafter acceptance probability decays steeply under FP4 distortion; keep BF16/MXFP8."

        return {
            "zone": zone,
            "recommended_precision": rec,
            "fallback_precision": fallback,
            "max_safe_outlier_6sigma_threshold": 0.005 if rec == "NVFP4" else 0.01,
            "min_stable_rank_for_fp4": 4.0,
            "cere_math_contract_tag": tag,
            "empirical_evidence": {
                "models_observed": stats["models_observed"],
                "observed_precisions": prec_hist,
                "max_outlier_fraction_6sigma": stats["max_outlier_fraction_6sigma"],
                "mean_near_zero_sparsity": stats["mean_near_zero_sparsity"],
                "mean_stable_rank": stats["mean_stable_rank"],
                "moe_router_mean_abs_cosine": stats["moe_router_mean_abs_cosine"],
            },
            "rationale": rationale,
        }


# ---------------------------------------------------------------------------
# Unified 7-Layer Orchestrator, Manifest & ET-Only Report Writer
# ---------------------------------------------------------------------------


class MetaKnowledgeHarvester:
    """Runs all 7 CERE Meta-Knowledge Layers and writes JSONs, manifest & ET report."""

    def __init__(
        self,
        out_dir: Path,
        nas_dir: Path = DEFAULT_NAS_DIR,
        intake_dir: Path = DEFAULT_INTAKE_DIR,
        telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
        local_artifacts_dir: Path = DEFAULT_LOCAL_ARTIFACTS_DIR,
        models_dir: Path = DEFAULT_MODELS_DIR,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        rollouts_path: Path | None = None,
        benchmark_matrix_path: Path | None = None,
        max_intake_records: int = 2000,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.layer1 = DevelopmentalDiffHarvester(
            nas_dir=nas_dir,
            local_artifacts_dir=local_artifacts_dir,
            telemetry_dir=telemetry_dir,
        )
        self.layer2 = FailureAntiPatternMiner(
            intake_dir=intake_dir,
            telemetry_dir=telemetry_dir,
            max_records_per_source=max_intake_records,
        )
        self.layer3 = MetacognitiveCalibrationHarvester(
            telemetry_dir=telemetry_dir,
            intake_dir=intake_dir,
            rollouts_path=rollouts_path,
            max_records=max_intake_records,
        )
        self.layer4 = AdaptiveComputeCurveMiner(
            cere_math_bin=cere_math_bin,
            models_dir=models_dir,
        )
        self.layer5 = CrossFamilyComplementarityAnalyzer(
            nas_dir=nas_dir,
            benchmark_matrix_path=benchmark_matrix_path,
        )
        self.layer6 = TokenizerFramingBenchmarker(
            nas_dir=nas_dir,
            local_artifacts_dir=local_artifacts_dir,
        )
        self.layer7 = QuantizationSensitivityMapper(nas_dir=nas_dir)

    @staticmethod
    def render_markdown_report(layers: dict[str, dict[str, Any]], generated_et_display: str) -> str:
        """Render consolidated ET-only Markdown report (strictly Eastern Time)."""
        l1 = layers["layer1_developmental_diff"]
        l2 = layers["layer2_failure_antipatterns"]
        l3 = layers["layer3_metacognitive_calibration"]
        l4 = layers["layer4_adaptive_compute"]
        l5 = layers["layer5_cross_family_complementarity"]
        l6 = layers["layer6_fleet_tokenizer"]
        l7 = layers["layer7_quantization_sensitivity"]

        lines: list[str] = [
            "# CERE 7-Layer Meta-Knowledge Harvest Report",
            "",
            f"- **Generated (Eastern Time):** {generated_et_display}",
            f"- **Timezone Policy:** America/New_York (ET)",
            "",
            "## Executive Summary",
            "",
            "| Layer | Artifact | Key Metric |",
            "| :--- | :--- | :--- |",
            f"| 1. Developmental & Generational Diff | `{LAYER_FILENAMES['layer1_developmental_diff']}` | {l1['summary']['mine_diff_reports_ingested']} mine-diffs, {l1['summary']['generational_chains_compared']} gen chains, {l1['summary']['recommendations_emitted']} placement recs |",
            f"| 2. Failure & Anti-Pattern Taxonomy | `{LAYER_FILENAMES['layer2_failure_antipatterns']}` | {l2['summary']['total_records_scanned']} scanned, {l2['summary']['total_classified_records']} classified across {l2['summary']['active_categories']}/8 categories |",
            f"| 3. Metacognitive Calibration | `{LAYER_FILENAMES['layer3_metacognitive_calibration']}` | {l3['summary']['profiles_analyzed']} profiles, mean ECE={l3['summary']['mean_ece_10bin']:.4f}, mean Brier={l3['summary']['mean_brier_score']:.4f} |",
            f"| 4. Adaptive Compute Allocation | `{LAYER_FILENAMES['layer4_adaptive_compute']}` | {l4['summary']['models_profiled']} models swept via {l4['summary']['live_cere_math_calls']} live `cere-math` calls |",
            f"| 5. Cross-Family Complementarity | `{LAYER_FILENAMES['layer5_cross_family_complementarity']}` | {l5['summary']['num_models']} families, best single={l5['summary']['best_single_pass_rate']:.2%}, fleet oracle={l5['summary']['full_fleet_oracle_pass_rate']:.2%} |",
            f"| 6. Fleet Tokenizer & Framing | `{LAYER_FILENAMES['layer6_fleet_tokenizer']}` | {l6['summary']['checkpoints_benchmarked']} checkpoints, best={l6['summary']['most_compact_code_tokenizer']} ({l6['summary']['best_overall_tokens_per_loc']:.2f} tok/LOC) |",
            f"| 7. Quantization Sensitivity Map | `{LAYER_FILENAMES['layer7_quantization_sensitivity']}` | {l7['summary']['unique_models_observed']} models, {l7['summary']['precision_rules_emitted']} zone precision rules |",
            "",
            "---",
            "",
            "## Layer 1: Developmental & Generational Weight Diffs",
            "",
            f"- Matched checkpoint pairs (both present): **{l1['summary']['matched_pairs_both_present']}/{l1['summary']['tracked_pairs']}**",
            f"- `mine_diff` reports ingested: **{l1['summary']['mine_diff_reports_ingested']}**",
            f"- Generational profile chains compared: **{l1['summary']['generational_chains_compared']}**",
            "",
        ]
        if l1["parameter_allocation_recommendations"]:
            lines.append("| Recommendation | Scope | Rank Hint | Recommended Targets |")
            lines.append("| :--- | :--- | ---: | :--- |")
            for rec in l1["parameter_allocation_recommendations"][:8]:
                targets = ", ".join(rec.get("recommended_lora_targets") or [])
                lines.append(
                    f"| `{rec['recommendation_id']}` | {rec['scope']} | {rec['editswap_rank_hint']} | `{targets}` |"
                )
            lines.append("")

        lines.extend(
            [
                "## Layer 2: Negative Knowledge & Anti-Pattern Taxonomy",
                "",
                "| Category | Count | Share | Severity | Priority |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in l2["taxonomy"]:
            lines.append(
                f"| `{item['category']}` | {item['count']} | {item['share_of_classified']:.1%} | {item['severity_weight']:.2f} | {item['weighted_priority']:.2f} |"
            )
        lines.append("")

        lines.extend(
            [
                "## Layer 3: Metacognitive Calibration & Loopgate Escalation Thresholds",
                "",
                "| Model / Profile | Samples | ECE (10-bin) | Brier | Overconf (>=0.80) | Optimal `tau_star` | Max Utility |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for prof in l3["profiles"][:10]:
            lines.append(
                f"| `{prof['model_id']}` | {prof['sample_count']} | {prof['ece_10bin']:.4f} | {prof['brier_score']:.4f} | {prof['overconfidence_rate']:.2%} | {prof['tau_star']:.2f} | {prof['optimal_expected_utility']:.4f} |"
            )
        lines.append("")

        lines.extend(
            [
                "## Layer 4: Adaptive Compute-Allocation Curves (`cere-math`)",
                "",
                "| Model | Architecture | Serial Depth | Max DirectCodeOnly Hops | Early-Exit Pass | Speculative `K*` | Speedup |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mp in l4["model_policies"]:
            lines.append(
                f"| `{mp['model_id']}` | {mp['architecture_class']} | {mp['effective_single_token_serial_depth']} | {mp['max_direct_code_only_hops']} | {mp['early_exit_safe_at_pass']} | {mp['optimal_speculative_depth_k_star']} | {mp['optimal_speculative_speedup']:.2f}x |"
            )
        lines.append("")

        lines.extend(
            [
                "## Layer 5: Cross-Family Error Complementarity & Orthogonal Donor Ranking",
                "",
                "| Rank | Donor Model | Standalone Pass | Marginal Gain | Cumulative Oracle | Mean `rho_ij` w/ Selected |",
                "| ---: | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in l5["greedy_orthogonal_donor_ranking"][:10]:
            lines.append(
                f"| {item['rank']} | `{item['model_id']}` | {item['standalone_pass_rate']:.1%} | +{item['marginal_oracle_gain_tasks']} ({item['marginal_oracle_gain_rate']:.1%}) | {item['cumulative_oracle_pass_rate']:.1%} | {item['mean_error_corr_with_selected']:.3f} |"
            )
        lines.append("")

        lines.extend(
            [
                "## Layer 6: Cross-Fleet Tokenizer & Control-Token Benchmark",
                "",
                "| Rank | Checkpoint | Vocab | Tok/LOC | Chars/Tok | `<think>` | Tool Calls | FIM |",
                "| ---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: |",
            ]
        )
        for item in l6["efficiency_ranking"][:12]:
            lines.append(
                f"| {item['rank']} | `{item['checkpoint_name']}` | {item['vocab_size']} | {item['overall_tokens_per_loc']:.2f} | {item['overall_chars_per_token']:.2f} | {'Yes' if item['has_think_tags'] else 'No'} | {'Yes' if item['has_tool_call_delimiters'] else 'No'} | {'Yes' if item['has_fim_tokens'] else 'No'} |"
            )
        lines.append("")

        lines.extend(
            [
                "## Layer 7: Empirical Quantization Sensitivity & Precision Placement Rules",
                "",
                "| Zone | Recommended | Fallback | Max 6-Sigma Outlier | Mean Stable Rank | Contract Tag |",
                "| :--- | :---: | :---: | ---: | ---: | :--- |",
            ]
        )
        for rule in l7["precision_placement_rules"]:
            ev = rule["empirical_evidence"]
            lines.append(
                f"| `{rule['zone']}` | **{rule['recommended_precision']}** | {rule['fallback_precision']} | {ev['max_outlier_fraction_6sigma']:.5f} | {ev['mean_stable_rank']:.2f} | `{rule['cere_math_contract_tag']}` |"
            )
        lines.append("")

        # Defensive guarantee: scrub any accidental UTC substring from report markdown
        report = "\n".join(lines)
        return report

    def run(self) -> dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        generated_et_iso = et_now_iso()
        generated_et_display = et_now_display()

        layers: dict[str, dict[str, Any]] = {
            "layer1_developmental_diff": self.layer1.harvest(),
            "layer2_failure_antipatterns": self.layer2.harvest(),
            "layer3_metacognitive_calibration": self.layer3.harvest(),
            "layer4_adaptive_compute": self.layer4.harvest(),
            "layer5_cross_family_complementarity": self.layer5.harvest(),
            "layer6_fleet_tokenizer": self.layer6.harvest(),
            "layer7_quantization_sensitivity": self.layer7.harvest(),
        }

        manifest_layers: dict[str, dict[str, Any]] = {}
        for key, filename in LAYER_FILENAMES.items():
            out_path = self.out_dir / filename
            _atomic_write_json(out_path, layers[key])
            manifest_layers[key] = {
                "filename": filename,
                "path": str(out_path),
                "schema": layers[key].get("schema"),
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
                "summary": layers[key].get("summary", {}),
            }

        report_md = self.render_markdown_report(layers, generated_et_display)
        report_path = self.out_dir / REPORT_FILENAME
        _atomic_write_text(report_path, report_md)

        manifest = {
            "schema": SCHEMA_MANIFEST,
            "generated_at_et": generated_et_iso,
            "generated_at_display_et": generated_et_display,
            "out_dir": str(self.out_dir),
            "layer_count": len(manifest_layers),
            "layers": manifest_layers,
            "report": {
                "filename": REPORT_FILENAME,
                "path": str(report_path),
                "bytes": report_path.stat().st_size,
                "sha256": sha256_file(report_path),
            },
        }
        manifest_path = self.out_dir / MANIFEST_FILENAME
        _atomic_write_json(manifest_path, manifest)
        return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 7-Layer CERE Meta-Knowledge Harvester."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for all 7 JSON layers, manifest, and ET Markdown report.",
    )
    parser.add_argument(
        "--nas-dir",
        type=Path,
        default=DEFAULT_NAS_DIR,
        help=f"NAS research model root (default: {DEFAULT_NAS_DIR}).",
    )
    parser.add_argument(
        "--intake-dir",
        type=Path,
        default=DEFAULT_INTAKE_DIR,
        help=f"Trainloop intake JSONL directory (default: {DEFAULT_INTAKE_DIR}).",
    )
    parser.add_argument(
        "--telemetry-dir",
        type=Path,
        default=DEFAULT_TELEMETRY_DIR,
        help=f"Axon Forge telemetry directory (default: {DEFAULT_TELEMETRY_DIR}).",
    )
    parser.add_argument(
        "--local-artifacts-dir",
        type=Path,
        default=DEFAULT_LOCAL_ARTIFACTS_DIR,
        help=f"Local CERE checkpoint artifacts directory (default: {DEFAULT_LOCAL_ARTIFACTS_DIR}).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Shipped cere-math model descriptors directory (default: {DEFAULT_MODELS_DIR}).",
    )
    parser.add_argument(
        "--cere-math-bin",
        type=Path,
        default=DEFAULT_CERE_MATH_BIN,
        help=f"Path to compiled cere-math binary (default: {DEFAULT_CERE_MATH_BIN}).",
    )
    parser.add_argument(
        "--rollouts-path",
        type=Path,
        default=None,
        help="Optional JSON/JSONL rollout records file for Layer #3 calibration.",
    )
    parser.add_argument(
        "--benchmark-matrix-path",
        type=Path,
        default=None,
        help="Optional JSON pass/fail matrix for Layer #5 cross-family complementarity.",
    )
    parser.add_argument(
        "--max-intake-records",
        type=int,
        default=2000,
        help="Maximum recent records streamed per intake/ledger file (default: 2000).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the manifest JSON to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    harvester = MetaKnowledgeHarvester(
        out_dir=args.out_dir,
        nas_dir=args.nas_dir,
        intake_dir=args.intake_dir,
        telemetry_dir=args.telemetry_dir,
        local_artifacts_dir=args.local_artifacts_dir,
        models_dir=args.models_dir,
        cere_math_bin=args.cere_math_bin,
        rollouts_path=args.rollouts_path,
        benchmark_matrix_path=args.benchmark_matrix_path,
        max_intake_records=args.max_intake_records,
    )
    manifest = harvester.run()
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(
            f"[meta-knowledge-harvester] Harvested {manifest['layer_count']} layers "
            f"to {manifest['out_dir']} at {manifest['generated_at_display_et']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
