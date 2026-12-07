"""Wave 31 (#1401-#1410) — Weight Internalization v2.

Three self-contained, offline-safe components (stdlib + NumPy only):

1. :func:`plan_universal_low_rank_lora` — a *universal rank 2-4* LoRA planner
   built on the empirical laws measured in earlier waves (OLMo-3.1 DPO / Think,
   Hy4 Hyper-Connection internalization).
2. :func:`build_quarantined_grpo_dataset` — an on-policy, rejection-sampled
   GRPO/DAPO dataset builder that **hard-blocks** (never silently drops) any
   Split-C / Holdout-B / unknown-split contamination, including 5-gram prompt
   shingle overlap against a blocked corpus.
3. :func:`merge_coding_and_causal_loras` — a real NumPy TIES + DARE multi-LoRA
   merger with an exact sign-conflict audit, a machine-precision orthogonal
   refusal-subspace projection (fail-closed), and a signed NAS promotion
   receipt.

Safety: nothing here touches a network, a GPU, or production state.  Artifacts
are only written when an explicit directory is supplied, always atomically
(temp file + ``os.replace``).  All emitted timestamps are Eastern Time.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import io
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")

DEFAULT_NAS_PROMOTION_DIR = Path("/mnt/nas/Models/cere-intelligence-library/experts_byoe_emo")

# ---------------------------------------------------------------------------
# Empirical laws (measured effective ranks)
# ---------------------------------------------------------------------------
OLMO_31_DPO_RANK = 2.075
OLMO_31_THINK_RANK = 2.999
HY4_HC_RANK = 2.143
HY4_HC_VS_ATTN_RATIO = 3.19
HY4_REFERENCE_LAYERS = (49, 77)
ALLOWED_RANK_RANGE = (2, 4)

DENSE_TARGET_MODULES = ("q_proj", "v_proj", "o_proj")
HC_TARGET_MODULES = ("hc_alpha_proj", "hc_beta_proj", "hc_dynamic_proj")

_THINK_OBJECTIVES = frozenset({"think", "reasoning", "grpo", "dapo"})
_MULTI_OBJECTIVES = frozenset({"multi_skill", "composite"})
_ALIGN_OBJECTIVES = frozenset({"dpo", "sft", "alignment"})
_KNOWN_OBJECTIVES = _THINK_OBJECTIVES | _MULTI_OBJECTIVES | _ALIGN_OBJECTIVES | {"hc_internalization"}
_HC_ALIASES = frozenset({"hyper_connections", "hyper-connections", "hc"})
_BASELINE_RANK = 32


def now_et_iso() -> str:
    """Current America/New_York time, ISO-8601 with a ``-05:00``/``-04:00`` offset."""
    return datetime.now(ET).isoformat(timespec="seconds")


class BenchmarkContaminationError(ValueError):
    """Raised (hard-block) when a sample could leak Split-C / Holdout-B material."""


class RefusalLeakageError(RuntimeError):
    """Raised when a projected delta still leaks into the refusal subspace."""


class UsefulNormRetentionError(RuntimeError):
    """Raised when refusal projection destroys too much of the useful delta norm."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_real(x: Any) -> bool:
    return isinstance(x, Real) and not isinstance(x, (bool, np.bool_))


def _require_finite_real(name: str, x: Any) -> float:
    if not _is_real(x):
        raise ValueError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically (temp file in same dir + ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


# ===========================================================================
# 1. Universal low-rank LoRA planner
# ===========================================================================
@dataclass(frozen=True)
class LoRALayerTarget:
    """One layer's LoRA targets."""

    layer: int
    modules: tuple[str, ...]
    rank: int
    trainable_params: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "modules": list(self.modules),
            "rank": self.rank,
            "trainable_params": self.trainable_params,
        }


@dataclass(frozen=True)
class UniversalLowRankLoRAPlan:
    """A universal rank 2-4 LoRA plan with exact parameter accounting."""

    model_name: str
    architecture: str
    objective: str
    num_layers: int
    hidden_dim: int
    rank: int
    lora_alpha: float
    targets: tuple[LoRALayerTarget, ...]
    target_modules: tuple[str, ...]
    selected_layers: tuple[int, ...]
    layer_fraction: float
    trainable_params: int
    full_rank_params: int
    baseline_r32_params: int
    compression_vs_full_rank: float
    compression_vs_r32: float
    hc_attention_gain_ratio: float | None
    hc_expansion_rate: int
    empirical_law: str
    created_at_et: str
    plan_sha256: str

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["targets"] = [t.to_dict() for t in self.targets]
        d["target_modules"] = list(self.target_modules)
        d["selected_layers"] = list(self.selected_layers)
        return d


def _module_dims(module: str, hidden_dim: int, hc_expansion_rate: int) -> tuple[int, int]:
    """(in_dim, out_dim) assumption: attention projections are hidden x hidden;
    Hyper-Connection projections map hidden -> hc_expansion_rate * hidden."""
    if module in HC_TARGET_MODULES:
        return hidden_dim, hidden_dim * hc_expansion_rate
    return hidden_dim, hidden_dim


def plan_universal_low_rank_lora(
    model_name: str,
    num_layers: int,
    hidden_dim: int,
    *,
    architecture: str = "dense",
    objective: str = "dpo",
    rank: int | None = None,
    lora_alpha: float | None = None,
    hc_expansion_rate: int = 4,
    upper_fraction: float = 0.35,
) -> UniversalLowRankLoRAPlan:
    """Plan a universal rank 2-4 LoRA from the empirical rank laws.

    Dense models target every layer uniformly with ``q/v/o_proj``; Hyper-Connection
    (HC) models target only the upper ``upper_fraction`` of layers' HC projections.
    Fails closed on any invalid input.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    for nm, val in (("num_layers", num_layers), ("hidden_dim", hidden_dim), ("hc_expansion_rate", hc_expansion_rate)):
        if isinstance(val, bool) or not isinstance(val, Integral) or int(val) < 1:
            raise ValueError(f"{nm} must be an integer >= 1, got {val!r}")
    num_layers, hidden_dim, hc_expansion_rate = int(num_layers), int(hidden_dim), int(hc_expansion_rate)
    frac = _require_finite_real("upper_fraction", upper_fraction)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"upper_fraction must be in (0, 1], got {frac}")

    arch_raw = str(architecture).strip().lower()
    if arch_raw == "dense":
        arch = "dense"
    elif arch_raw in _HC_ALIASES:
        arch = "hyper_connections"
    else:
        raise ValueError(f"unknown architecture {architecture!r}; expected 'dense' or 'hyper_connections'/'hc'")
    obj = str(objective).strip().lower()
    if obj not in _KNOWN_OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}; expected one of {sorted(_KNOWN_OBJECTIVES)}")
    if arch == "dense" and obj == "hc_internalization":
        raise ValueError("objective 'hc_internalization' requires architecture 'hyper_connections'")

    lo, hi = ALLOWED_RANK_RANGE
    if rank is not None:
        if isinstance(rank, bool) or not isinstance(rank, Integral):
            raise ValueError(f"rank must be an int in [{lo}, {hi}], got {rank!r}")
        if not lo <= int(rank) <= hi:
            raise ValueError(f"rank must be in [{lo}, {hi}] (universal low-rank law), got {rank}")
        r = int(rank)
        rank_source = "explicit override"
    elif arch == "hyper_connections":
        r, rank_source = 2, f"HY4_HC_RANK={HY4_HC_RANK}"
    elif obj in _THINK_OBJECTIVES:
        r, rank_source = 3, f"OLMO_31_THINK_RANK={OLMO_31_THINK_RANK}"
    elif obj in _MULTI_OBJECTIVES:
        r, rank_source = 4, "multi-skill composite (upper bound of allowed range)"
    else:
        r, rank_source = 2, f"OLMO_31_DPO_RANK={OLMO_31_DPO_RANK}"

    alpha = float(2 * r) if lora_alpha is None else _require_finite_real("lora_alpha", lora_alpha)
    if alpha <= 0.0:
        raise ValueError("lora_alpha must be > 0")

    if arch == "dense":
        layers = list(range(num_layers))
        modules = DENSE_TARGET_MODULES
        gain: float | None = None
        law = (
            f"Dense universal low-rank law: OLMo-3.1 DPO eff-rank {OLMO_31_DPO_RANK}, "
            f"Think eff-rank {OLMO_31_THINK_RANK}; rank source: {rank_source}"
        )
    else:
        n_sel = max(1, math.ceil(round(num_layers * frac, 9)))
        layers = list(range(num_layers - n_sel, num_layers))
        modules = HC_TARGET_MODULES
        gain = HY4_HC_VS_ATTN_RATIO
        law = (
            f"Hy4 HC law: eff-rank {HY4_HC_RANK}, HC gain {HY4_HC_VS_ATTN_RATIO}x vs attention, "
            f"concentrated in upper {frac:.0%} of layers (reference L{HY4_REFERENCE_LAYERS[0]}..L{HY4_REFERENCE_LAYERS[1]}); "
            f"rank source: {rank_source}"
        )

    per_layer = 0
    per_layer_full = 0
    for m in modules:
        i, o = _module_dims(m, hidden_dim, hc_expansion_rate)
        per_layer += r * (i + o)
        per_layer_full += i * o
    per_layer_r32 = sum(_BASELINE_RANK * sum(_module_dims(m, hidden_dim, hc_expansion_rate)) for m in modules)
    targets = tuple(LoRALayerTarget(layer=l, modules=tuple(modules), rank=r, trainable_params=per_layer) for l in layers)
    trainable = per_layer * len(layers)
    full = per_layer_full * len(layers)
    r32 = per_layer_r32 * len(layers)

    body: dict[str, Any] = {
        "model_name": model_name,
        "architecture": arch,
        "objective": obj,
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "rank": r,
        "lora_alpha": alpha,
        "selected_layers": layers,
        "target_modules": list(modules),
        "trainable_params": trainable,
        "hc_expansion_rate": hc_expansion_rate,
    }
    return UniversalLowRankLoRAPlan(
        model_name=model_name,
        architecture=arch,
        objective=obj,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        rank=r,
        lora_alpha=alpha,
        targets=targets,
        target_modules=tuple(modules),
        selected_layers=tuple(layers),
        layer_fraction=len(layers) / num_layers,
        trainable_params=trainable,
        full_rank_params=full,
        baseline_r32_params=r32,
        compression_vs_full_rank=full / trainable,
        compression_vs_r32=r32 / trainable,
        hc_attention_gain_ratio=gain,
        hc_expansion_rate=hc_expansion_rate,
        empirical_law=law,
        created_at_et=now_et_iso(),
        plan_sha256=_sha256_hex(_canonical_json(body).encode("utf-8")),
    )


# ===========================================================================
# 2. Quarantined GRPO / DAPO dataset builder
# ===========================================================================
ALLOWED_SPLITS = frozenset({"split-b", "synthetic-mutant", "mutant-killed"})
_MUTANT_SPLITS = frozenset({"synthetic-mutant", "mutant-killed"})
_FORBIDDEN_TASK_TOKENS = ("split-c", "splitc", "holdout-b", "holdoutb")
_FORBIDDEN_SPLIT_TOKENS = ("split-c", "splitc", "holdout-b", "holdoutb", "holdout", "eval", "test")


@dataclass(frozen=True)
class CandidateTrajectory:
    """One on-policy sampled trajectory."""

    task_id: str
    split: str
    prompt: str
    response: str
    reward: float
    passed: bool
    mutant_killed: bool = False
    is_synthetic_mutant: bool = False
    group_id: str | None = None
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class QuarantinedGRPORecord:
    """A retained, contamination-checked record with its GRPO advantage."""

    task_id: str
    split: str
    group_id: str
    prompt: str
    response: str
    reward: float
    passed: bool
    mutant_killed: bool
    is_synthetic_mutant: bool
    group_size: int
    group_mean: float
    group_std: float
    advantage: float
    clip_low: float
    clip_high: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class QuarantinedGRPODataset:
    """Contamination-audited GRPO/DAPO dataset."""

    records: tuple[QuarantinedGRPORecord, ...]
    rejected_counts: dict[str, int]
    clip_low: float
    clip_high: float
    shingle_size: int
    quarantine_checked_count: int
    blocked_shingles_indexed: int
    contamination_free: bool
    dataset_sha256: str
    created_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": [r.to_dict() for r in self.records],
            "rejected_counts": dict(self.rejected_counts),
            "clip_low": self.clip_low,
            "clip_high": self.clip_high,
            "shingle_size": self.shingle_size,
            "quarantine_checked_count": self.quarantine_checked_count,
            "blocked_shingles_indexed": self.blocked_shingles_indexed,
            "contamination_free": self.contamination_free,
            "dataset_sha256": self.dataset_sha256,
            "created_at_et": self.created_at_et,
        }

    def save_jsonl(self, path: Path | str) -> Path:
        """Atomically write one JSON record per line; returns the path."""
        p = Path(path)
        lines = [_canonical_json(r.to_dict()) for r in self.records]
        data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        _atomic_write_bytes(p, data)
        return p


def _norm_tag(text: str) -> str:
    return re.sub(r"[\s_]+", "-", str(text).strip().lower())


def _norm_words(text: str) -> list[str]:
    return re.sub(r"[^0-9a-z]+", " ", str(text).lower()).split()


def _shingles(words: list[str], n: int) -> set[str]:
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _coerce_candidate(item: CandidateTrajectory | Mapping[str, Any]) -> CandidateTrajectory:
    if isinstance(item, CandidateTrajectory):
        return item
    if not isinstance(item, Mapping):
        raise ValueError(f"candidate must be CandidateTrajectory or mapping, got {type(item).__name__}")
    missing = [k for k in ("task_id", "split", "prompt", "response", "reward", "passed") if k not in item]
    if missing:
        raise ValueError(f"candidate missing required keys: {missing}")
    return CandidateTrajectory(
        task_id=item["task_id"],
        split=item["split"],
        prompt=item["prompt"],
        response=item["response"],
        reward=item["reward"],
        passed=bool(item["passed"]),
        mutant_killed=bool(item.get("mutant_killed", False)),
        is_synthetic_mutant=bool(item.get("is_synthetic_mutant", False)),
        group_id=item.get("group_id"),
        metadata=item.get("metadata"),
    )


def build_quarantined_grpo_dataset(
    candidates: Iterable[CandidateTrajectory | Mapping[str, Any]],
    *,
    blocked_prompts: Iterable[str] = (),
    blocked_task_ids: Iterable[str] = (),
    shingle_size: int = 5,
    min_reward: float = 0.0,
    require_passed: bool = False,
    require_mutant_kill: bool = False,
    drop_zero_variance_groups: bool = False,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
) -> QuarantinedGRPODataset:
    """Build an on-policy rejection-sampled GRPO/DAPO dataset behind a hard quarantine.

    Contamination of any kind (forbidden/unknown split, blocked task id, shingle
    overlap with ``blocked_prompts``) raises :class:`BenchmarkContaminationError`
    immediately — contaminated samples are never silently dropped.  Group
    statistics are computed over all valid, uncontaminated candidates of a group
    *before* rejection filtering.
    """
    if isinstance(shingle_size, bool) or not isinstance(shingle_size, Integral) or int(shingle_size) < 1:
        raise ValueError("shingle_size must be an integer >= 1")
    n = int(shingle_size)
    min_r = _require_finite_real("min_reward", min_reward)
    c_lo = _require_finite_real("clip_low", clip_low)
    c_hi = _require_finite_real("clip_high", clip_high)
    if c_lo < 0.0 or c_hi < 0.0:
        raise ValueError("clip bounds must be >= 0")

    # ---- index the quarantine corpus ----
    blocked_shingles: set[str] = set()
    blocked_short: set[str] = set()
    for bp in blocked_prompts:
        words = _norm_words(bp)
        if not words:
            continue
        if len(words) < n:
            blocked_short.add(" ".join(words))
        else:
            blocked_shingles |= _shingles(words, n)
            blocked_shingles.add(" ".join(words))  # exact full-prompt hash surrogate
    blocked_ids = {_norm_tag(t) for t in blocked_task_ids}
    indexed = len(blocked_shingles) + len(blocked_short)

    cands = [_coerce_candidate(c) for c in candidates]
    if not cands:
        raise ValueError("no candidate trajectories supplied")

    def check_text(label: str, text: str, task_id: str) -> None:
        words = _norm_words(text)
        if not words:
            return
        joined = " ".join(words)
        if len(words) < n:
            if joined in blocked_short or joined in blocked_shingles:
                raise BenchmarkContaminationError(
                    f"task {task_id!r}: {label} matches a blocked quarantine prompt ({joined!r})"
                )
        else:
            hit = _shingles(words, n) & blocked_shingles
            if hit:
                raise BenchmarkContaminationError(
                    f"task {task_id!r}: {label} shares {n}-gram shingle {sorted(hit)[0]!r} with the blocked corpus"
                )
        padded = f" {joined} "
        for short in blocked_short:
            if f" {short} " in padded:
                raise BenchmarkContaminationError(
                    f"task {task_id!r}: {label} contains blocked short prompt {short!r}"
                )

    # ---- phase 1: hard quarantine over EVERY candidate ----
    for c in cands:
        if not isinstance(c.task_id, str) or not c.task_id.strip():
            raise BenchmarkContaminationError("empty/invalid task_id cannot be quarantine-checked")
        if not isinstance(c.split, str):
            raise BenchmarkContaminationError(f"task {c.task_id!r}: split must be a string")
        tag = _norm_tag(c.split)
        if tag not in ALLOWED_SPLITS:
            kind = "forbidden" if any(tok in tag for tok in _FORBIDDEN_SPLIT_TOKENS) else "unknown/empty"
            raise BenchmarkContaminationError(f"task {c.task_id!r}: {kind} split tag {c.split!r}")
        tid = _norm_tag(c.task_id)
        if any(tok in tid for tok in _FORBIDDEN_TASK_TOKENS) or tid in blocked_ids:
            raise BenchmarkContaminationError(f"task_id {c.task_id!r} is quarantined (Split-C / Holdout-B / blocked)")
        if isinstance(c.prompt, str):
            check_text("prompt", c.prompt, c.task_id)
        if isinstance(c.response, str):
            check_text("response", c.response, c.task_id)

    # ---- phase 2: validation ----
    for c in cands:
        if not _is_real(c.reward) or not math.isfinite(float(c.reward)):
            raise ValueError(f"task {c.task_id!r}: reward must be a finite real number, got {c.reward!r}")
        if not isinstance(c.prompt, str) or not c.prompt.strip():
            raise ValueError(f"task {c.task_id!r}: prompt must be a non-empty string")
        if not isinstance(c.response, str) or not c.response.strip():
            raise ValueError(f"task {c.task_id!r}: response must be a non-empty string")

    # ---- phase 3: group statistics over all valid candidates ----
    groups: dict[str, list[CandidateTrajectory]] = defaultdict(list)
    for c in cands:
        groups[c.group_id if c.group_id is not None else c.task_id].append(c)
    stats: dict[str, tuple[float, float]] = {}
    for gid, members in groups.items():
        rw = np.asarray([float(m.reward) for m in members], dtype=np.float64)
        stats[gid] = (float(rw.mean()), float(rw.std()))

    # ---- phase 4: rejection filtering ----
    rejected: dict[str, int] = defaultdict(int)
    kept: list[QuarantinedGRPORecord] = []
    for gid, members in groups.items():
        mean, std = stats[gid]
        if drop_zero_variance_groups and std == 0.0:
            rejected["zero_variance_group"] += len(members)
            continue
        for c in members:
            tag = _norm_tag(c.split)
            mutant = c.is_synthetic_mutant or tag in _MUTANT_SPLITS
            if mutant and not c.mutant_killed:
                rejected["mutant_not_killed"] += 1
                continue
            if require_mutant_kill and not mutant and not (tag == "split-b" and c.passed):
                rejected["no_kill_or_pass"] += 1
                continue
            if float(c.reward) < min_r:
                rejected["below_min_reward"] += 1
                continue
            if require_passed and not c.passed:
                rejected["not_passed"] += 1
                continue
            adv = (float(c.reward) - mean) / (std + 1e-8)
            kept.append(
                QuarantinedGRPORecord(
                    task_id=c.task_id,
                    split=tag,
                    group_id=gid,
                    prompt=c.prompt,
                    response=c.response,
                    reward=float(c.reward),
                    passed=bool(c.passed),
                    mutant_killed=bool(c.mutant_killed),
                    is_synthetic_mutant=bool(c.is_synthetic_mutant),
                    group_size=len(members),
                    group_mean=mean,
                    group_std=std,
                    advantage=float(adv),
                    clip_low=c_lo,
                    clip_high=c_hi,
                    metadata=dict(c.metadata) if c.metadata else {},
                )
            )

    digest = _sha256_hex("\n".join(_canonical_json(r.to_dict()) for r in kept).encode("utf-8"))
    return QuarantinedGRPODataset(
        records=tuple(kept),
        rejected_counts=dict(rejected),
        clip_low=c_lo,
        clip_high=c_hi,
        shingle_size=n,
        quarantine_checked_count=len(cands),
        blocked_shingles_indexed=indexed,
        contamination_free=True,
        dataset_sha256=digest,
        created_at_et=now_et_iso(),
    )


# ===========================================================================
# 3. TIES + DARE multi-LoRA merger
# ===========================================================================
@dataclass(frozen=True)
class LayerSignConflictAudit:
    """Exact sign-conflict statistics for one TIES merge."""

    layer: str
    n_deltas: int
    trim_density: float
    total_positions: int
    union_nonzero_count: int
    overlap_count: int
    conflict_count: int
    conflict_rate: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class RefusalProjectionReport:
    """Result of projecting a delta orthogonal to the refusal subspace."""

    layer: str
    side: str
    refusal_rank: int
    leakage_abs: float
    leakage_rel: float
    pre_norm: float
    post_norm: float
    useful_norm_retention: float
    max_leakage: float
    min_useful_norm_retention: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class NASPromotionReceipt:
    """Signed (HMAC) or sealed (SHA-256) promotion manifest."""

    version: int
    layer_count: int
    artifact_hashes: dict[str, str]
    sign_conflict_summary: dict[str, Any]
    refusal_audit_summary: dict[str, Any]
    target_nas_dir: str
    written_dir: str | None
    signed_at_et: str
    signature_algorithm: str
    manifest_sha256: str
    signature: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class MergedLoRAResult:
    """Merged per-layer deltas with full audit trail."""

    merged: dict[str, np.ndarray]
    sign_audits: dict[str, LayerSignConflictAudit]
    refusal_reports: dict[str, RefusalProjectionReport]
    receipt: NASPromotionReceipt
    artifact_paths: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layers": {k: list(v.shape) for k, v in self.merged.items()},
            "sign_audits": {k: v.to_dict() for k, v in self.sign_audits.items()},
            "refusal_reports": {k: v.to_dict() for k, v in self.refusal_reports.items()},
            "receipt": self.receipt.to_dict(),
            "artifact_paths": dict(self.artifact_paths),
        }


def _finite_float_array(name: str, arr: Any) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real numeric array, got dtype {a.dtype}")
    a = a.astype(np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf")
    return a


def materialize_lora_delta(delta_or_factors: np.ndarray | tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Return a dense ``delta_W`` of shape ``(out_dim, in_dim)``.

    Accepts a dense 2-D array, or a ``(lora_A, lora_B)`` pair with ``lora_A`` of shape
    ``(r, in_dim)`` and ``lora_B`` of shape ``(out_dim, r)`` so that
    ``delta_W = lora_B @ lora_A``.
    """
    if isinstance(delta_or_factors, tuple):
        if len(delta_or_factors) != 2:
            raise ValueError("LoRA factors must be a (lora_A, lora_B) pair")
        a = _finite_float_array("lora_A", delta_or_factors[0])
        b = _finite_float_array("lora_B", delta_or_factors[1])
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("lora_A and lora_B must be 2-D")
        if b.shape[1] != a.shape[0]:
            raise ValueError(f"LoRA rank mismatch: lora_A {a.shape} vs lora_B {b.shape} (need B.shape[1] == A.shape[0])")
        try:
            with np.errstate(over="raise", invalid="raise"):
                out = b @ a
        except FloatingPointError as exc:
            raise ValueError("LoRA factor product overflowed") from exc
    else:
        out = _finite_float_array("delta", delta_or_factors).copy()
        if out.ndim != 2:
            raise ValueError(f"delta must be 2-D, got shape {out.shape}")
    if out.size == 0:
        raise ValueError("delta must be non-empty")
    if not np.all(np.isfinite(out)):
        raise ValueError("materialized delta contains NaN/Inf")
    return out


def apply_dare(delta: np.ndarray, *, drop_rate: float, rng: np.random.Generator) -> np.ndarray:
    """DARE: drop entries with probability ``drop_rate`` and rescale survivors by ``1/(1-p)``."""
    p = _require_finite_real("drop_rate", drop_rate)
    if not 0.0 <= p < 1.0:
        raise ValueError(f"drop_rate must be in [0, 1), got {p}")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator")
    d = _finite_float_array("delta", delta)
    if p == 0.0:
        return d.copy()
    keep = rng.random(d.shape) >= p
    return np.where(keep, d / (1.0 - p), 0.0)


def _trim_top_density(delta: np.ndarray, density: float) -> np.ndarray:
    flat = delta.reshape(-1)
    k = max(1, math.ceil(round(density * flat.size, 9)))
    if k >= flat.size:
        return delta.copy()
    order = np.argsort(-np.abs(flat), kind="stable")[:k]
    out = np.zeros_like(flat)
    out[order] = flat[order]
    return out.reshape(delta.shape)


def ties_merge_deltas(
    deltas: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    *,
    trim_density: float = 0.2,
) -> tuple[np.ndarray, LayerSignConflictAudit]:
    """TIES merge: trim -> elect sign -> disjoint (weighted) mean, with a sign-conflict audit."""
    td = _require_finite_real("trim_density", trim_density)
    if not 0.0 < td <= 1.0:
        raise ValueError(f"trim_density must be in (0, 1], got {td}")
    ds = [_finite_float_array(f"deltas[{i}]", d) for i, d in enumerate(deltas)]
    if not ds:
        raise ValueError("deltas must be non-empty")
    shape = ds[0].shape
    if ds[0].size == 0:
        raise ValueError("deltas must be non-empty arrays")
    for i, d in enumerate(ds):
        if d.shape != shape:
            raise ValueError(f"delta shape mismatch: deltas[{i}] {d.shape} vs {shape}")
    if weights is None:
        w = np.full(len(ds), 1.0 / len(ds))
    else:
        if len(weights) != len(ds):
            raise ValueError(f"weights length {len(weights)} != number of deltas {len(ds)}")
        w = np.asarray([_require_finite_real(f"weights[{i}]", x) for i, x in enumerate(weights)], dtype=np.float64)
        if np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError("weights must be non-negative with a positive sum")
        w = w / w.sum()

    trimmed = np.stack([_trim_top_density(d, td) for d in ds])  # (K, ...)
    nonzero = trimmed != 0.0
    wshape = (len(ds),) + (1,) * len(shape)
    wsum = np.sum(trimmed * w.reshape(wshape), axis=0)
    elected = np.where(wsum >= 0.0, 1.0, -1.0)
    agree = nonzero & (np.sign(trimmed) == elected[None, ...])
    num = np.sum(trimmed * w.reshape(wshape) * agree, axis=0)
    den = np.sum(w.reshape(wshape) * agree, axis=0)
    merged = np.divide(num, den, out=np.zeros_like(num), where=den > 0.0)

    n_nz = nonzero.sum(axis=0)
    has_pos = (trimmed > 0.0).any(axis=0)
    has_neg = (trimmed < 0.0).any(axis=0)
    overlap = int((n_nz >= 2).sum())
    conflict = int((has_pos & has_neg).sum())
    audit = LayerSignConflictAudit(
        layer="",
        n_deltas=len(ds),
        trim_density=td,
        total_positions=int(merged.size),
        union_nonzero_count=int((n_nz >= 1).sum()),
        overlap_count=overlap,
        conflict_count=conflict,
        conflict_rate=(conflict / overlap) if overlap else 0.0,
    )
    return merged, audit


def build_orthonormal_refusal_basis(refusal_vectors: np.ndarray, *, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis ``Q`` of shape ``(D, r_ref)`` spanning the refusal directions (SVD + 2-pass QR)."""
    t = _require_finite_real("tol", tol)
    if t < 0.0:
        raise ValueError("tol must be >= 0")
    v = _finite_float_array("refusal_vectors", refusal_vectors)
    if v.ndim == 1:
        v = v[None, :]
    if v.ndim != 2 or v.size == 0:
        raise ValueError(f"refusal_vectors must be (D,) or (K, D), got shape {v.shape}")
    _, s, vt = np.linalg.svd(v, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        raise ValueError("refusal_vectors are all zero; cannot build a basis")
    r = int(np.sum(s > t * s[0]))
    q = vt[:r].T.copy()
    for _ in range(2):  # QR re-orthogonalization
        q, _r = np.linalg.qr(q)
    err = float(np.linalg.norm(q.T @ q - np.eye(q.shape[1]), "fro"))
    if err >= 1e-12:
        raise RuntimeError(f"refusal basis failed orthonormality check: {err:.3e}")
    return q


def _check_basis(q: np.ndarray) -> np.ndarray:
    qa = _finite_float_array("refusal_basis", q)
    if qa.ndim != 2 or qa.shape[1] < 1:
        raise ValueError(f"refusal_basis must be (D, r_ref), got {qa.shape}")
    if float(np.linalg.norm(qa.T @ qa - np.eye(qa.shape[1]), "fro")) > 1e-8:
        raise ValueError("refusal_basis is not orthonormal")
    return qa


def project_orthogonal_to_refusal(
    delta: np.ndarray,
    refusal_basis: np.ndarray,
    *,
    max_leakage: float = 1e-6,
    min_useful_norm_retention: float = 0.99,
    enforce_retention: bool = True,
    side: str = "auto",
    layer: str = "",
) -> tuple[np.ndarray, RefusalProjectionReport]:
    """Project ``delta`` orthogonal to the refusal subspace; fail closed on leakage / norm loss.

    ``side='left'`` removes refusal components from the output (column) space
    (requires ``out_dim == D``); ``'right'`` from the input (row) space (requires
    ``in_dim == D``); ``'both'`` does both; ``'auto'`` picks ``left`` when
    ``out_dim == D`` else ``right``.
    """
    m = _finite_float_array("delta", delta)
    if m.ndim != 2:
        raise ValueError(f"delta must be 2-D, got {m.shape}")
    q = _check_basis(refusal_basis)
    ml = _require_finite_real("max_leakage", max_leakage)
    mr = _require_finite_real("min_useful_norm_retention", min_useful_norm_retention)
    if ml <= 0.0:
        raise ValueError("max_leakage must be > 0")
    if not 0.0 <= mr <= 1.0:
        raise ValueError("min_useful_norm_retention must be in [0, 1]")
    out_dim, in_dim = m.shape
    big_d = q.shape[0]
    if side not in ("auto", "left", "right", "both"):
        raise ValueError(f"side must be auto|left|right|both, got {side!r}")
    if out_dim != big_d and in_dim != big_d:
        raise ValueError(f"delta shape {m.shape} incompatible with refusal dimension D={big_d}")
    eff = side
    if side == "auto":
        eff = "left" if out_dim == big_d else "right"
    if eff in ("left", "both") and out_dim != big_d:
        raise ValueError(f"side={eff!r} needs out_dim == D={big_d}, got {out_dim}")
    if eff in ("right", "both") and in_dim != big_d:
        raise ValueError(f"side={eff!r} needs in_dim == D={big_d}, got {in_dim}")

    p = m
    if eff in ("left", "both"):
        for _ in range(2):
            p = p - q @ (q.T @ p)
    if eff in ("right", "both"):
        for _ in range(2):
            p = p - (p @ q) @ q.T

    leak = 0.0
    if eff in ("left", "both"):
        leak = max(leak, float(np.linalg.norm(q.T @ p, "fro")))
    if eff in ("right", "both"):
        leak = max(leak, float(np.linalg.norm(p @ q, "fro")))
    pre = float(np.linalg.norm(m, "fro"))
    post = float(np.linalg.norm(p, "fro"))
    leak_rel = leak / (post + 1e-12)
    retention = post / pre if pre > 0.0 else 1.0
    if leak_rel >= ml or leak >= ml:
        raise RefusalLeakageError(
            f"layer {layer!r}: refusal leakage abs={leak:.3e} rel={leak_rel:.3e} >= max_leakage={ml:.1e}"
        )
    if enforce_retention and pre > 0.0 and retention < mr:
        raise UsefulNormRetentionError(
            f"layer {layer!r}: useful-norm retention {retention:.4f} < required {mr:.4f}"
        )
    report = RefusalProjectionReport(
        layer=layer,
        side=eff,
        refusal_rank=int(q.shape[1]),
        leakage_abs=leak,
        leakage_rel=leak_rel,
        pre_norm=pre,
        post_norm=post,
        useful_norm_retention=retention,
        max_leakage=ml,
        min_useful_norm_retention=mr,
        passed=True,
    )
    return p, report


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr, dtype=np.float64), allow_pickle=False)
    return buf.getvalue()


def _safe_layer_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).lstrip(".")
    if not safe:
        raise ValueError(f"layer name {name!r} has no filesystem-safe form")
    return safe


def _coerce_key(signing_key: bytes | str | None) -> bytes | None:
    if signing_key is None:
        return None
    key = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
    if not key:
        raise ValueError("signing_key must be non-empty when provided")
    return key


def _receipt_payload(d: Mapping[str, Any]) -> bytes:
    body = {k: v for k, v in d.items() if k not in ("signature", "manifest_sha256")}
    return _canonical_json(body).encode("utf-8")


def verify_promotion_receipt(
    receipt: Mapping[str, Any] | NASPromotionReceipt,
    *,
    signing_key: bytes | str | None = None,
    artifact_dir: Path | str | None = None,
) -> bool:
    """Verify a promotion receipt; returns ``False`` (never raises) on any mismatch."""
    try:
        d = receipt.to_dict() if isinstance(receipt, NASPromotionReceipt) else dict(receipt)
        payload = _receipt_payload(d)
        manifest = _sha256_hex(payload)
        if not hmac.compare_digest(manifest, str(d.get("manifest_sha256", ""))):
            return False
        algo = d.get("signature_algorithm")
        key = _coerce_key(signing_key)
        if algo == "HMAC-SHA256":
            if key is None:
                return False
            expected = hmac.new(key, payload, hashlib.sha256).hexdigest()
        elif algo == "SHA256-MANIFEST-SEAL":
            if key is not None:
                return False
            expected = manifest
        else:
            return False
        if not hmac.compare_digest(expected, str(d.get("signature", ""))):
            return False
        if artifact_dir is not None:
            base_resolved = Path(artifact_dir).resolve()
            for fname, digest in dict(d["artifact_hashes"]).items():
                if (
                    not isinstance(fname, str)
                    or not fname
                    or "/" in fname
                    or "\\" in fname
                    or "\x00" in fname
                    or ".." in fname
                    or Path(fname).is_absolute()
                    or Path(fname).name != fname
                ):
                    return False
                f = (Path(artifact_dir) / fname).resolve()
                if not f.is_relative_to(base_resolved) or f == base_resolved or not f.is_file():
                    return False
                if not hmac.compare_digest(_sha256_hex(f.read_bytes()), str(digest)):
                    return False
        return True
    except (KeyError, TypeError, ValueError, OSError):
        return False


def _summarize_audits(audits: Mapping[str, LayerSignConflictAudit]) -> dict[str, Any]:
    ov = sum(a.overlap_count for a in audits.values())
    cf = sum(a.conflict_count for a in audits.values())
    return {
        "layers": len(audits),
        "total_overlap": ov,
        "total_conflict": cf,
        "overall_conflict_rate": (cf / ov) if ov else 0.0,
        "max_layer_conflict_rate": max((a.conflict_rate for a in audits.values()), default=0.0),
    }


def _summarize_refusal(reports: Mapping[str, RefusalProjectionReport]) -> dict[str, Any]:
    vals = list(reports.values())
    return {
        "layers": len(vals),
        "max_leakage_abs": max((r.leakage_abs for r in vals), default=0.0),
        "max_leakage_rel": max((r.leakage_rel for r in vals), default=0.0),
        "min_useful_norm_retention": min((r.useful_norm_retention for r in vals), default=1.0),
        "all_passed": all(r.passed for r in vals),
    }


def merge_coding_and_causal_loras(
    coding_lora: Mapping[str, np.ndarray | tuple[np.ndarray, np.ndarray]],
    causal_lora: Mapping[str, np.ndarray | tuple[np.ndarray, np.ndarray]],
    refusal_basis: np.ndarray | Mapping[str, np.ndarray],
    *,
    weights: Sequence[float] = (0.5, 0.5),
    drop_rate: float = 0.1,
    trim_density: float = 0.2,
    seed: int = 0,
    key_policy: str = "exact",
    side: str = "auto",
    max_leakage: float = 1e-6,
    min_useful_norm_retention: float = 0.99,
    enforce_retention: bool = True,
    export_dir: Path | str | None = None,
    write_artifacts: bool = False,
    nas_promotion_dir: Path | str = DEFAULT_NAS_PROMOTION_DIR,
    signing_key: bytes | str | None = None,
) -> MergedLoRAResult:
    """Merge coding + causal LoRAs per layer (DARE -> TIES -> refusal projection) and seal a receipt.

    Without ``export_dir`` and with ``write_artifacts=False`` everything stays in memory
    (artifact hashes are still computed from the exact ``.npy`` bytes) so nothing ever
    touches ``/mnt/nas`` implicitly.
    """
    if not coding_lora or not causal_lora:
        raise ValueError("coding_lora and causal_lora must be non-empty")
    if key_policy not in ("exact", "union"):
        raise ValueError("key_policy must be 'exact' or 'union'")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")
    key = _coerce_key(signing_key)
    ck, ak = set(coding_lora), set(causal_lora)
    if key_policy == "exact" and ck != ak:
        raise ValueError(f"layer key mismatch: only-coding={sorted(ck - ak)} only-causal={sorted(ak - ck)}")
    names = sorted(ck | ak)
    safe_names = {n: _safe_layer_name(n) for n in names}
    if len(set(safe_names.values())) != len(names):
        raise ValueError("layer names collide after filesystem sanitization")
    if len(weights) != 2:
        raise ValueError("weights must have exactly two entries (coding, causal)")

    merged: dict[str, np.ndarray] = {}
    audits: dict[str, LayerSignConflictAudit] = {}
    reports: dict[str, RefusalProjectionReport] = {}
    for li, name in enumerate(names):
        mats: list[np.ndarray] = []
        wts: list[float] = []
        for ai, (src, w) in enumerate(((coding_lora, weights[0]), (causal_lora, weights[1]))):
            if name not in src:
                continue
            mat = materialize_lora_delta(src[name])
            rng = np.random.default_rng([int(seed), li, ai])
            mats.append(apply_dare(mat, drop_rate=drop_rate, rng=rng))
            wts.append(float(w))
        if len(mats) == 2 and mats[0].shape != mats[1].shape:
            raise ValueError(f"layer {name!r}: shape mismatch {mats[0].shape} vs {mats[1].shape}")
        delta, audit = ties_merge_deltas(mats, wts, trim_density=trim_density)
        if isinstance(refusal_basis, Mapping):
            if name not in refusal_basis:
                raise ValueError(f"refusal_basis mapping has no entry for layer {name!r}")
            q = refusal_basis[name]
        else:
            q = refusal_basis
        proj, rep = project_orthogonal_to_refusal(
            delta,
            q,
            max_leakage=max_leakage,
            min_useful_norm_retention=min_useful_norm_retention,
            enforce_retention=enforce_retention,
            side=side,
            layer=name,
        )
        merged[name] = proj
        audits[name] = dataclasses.replace(audit, layer=name)
        reports[name] = rep

    blobs = {f"{safe_names[n]}.npy": _npy_bytes(merged[n]) for n in names}
    hashes = {fname: _sha256_hex(b) for fname, b in sorted(blobs.items())}

    out_dir: Path | None
    if export_dir is not None:
        out_dir = Path(export_dir)
    elif write_artifacts:
        out_dir = Path(nas_promotion_dir)
    else:
        out_dir = None

    unsigned: dict[str, Any] = {
        "version": 1,
        "layer_count": len(names),
        "artifact_hashes": hashes,
        "sign_conflict_summary": _summarize_audits(audits),
        "refusal_audit_summary": _summarize_refusal(reports),
        "target_nas_dir": str(nas_promotion_dir),
        "written_dir": str(out_dir) if out_dir is not None else None,
        "signed_at_et": now_et_iso(),
        "signature_algorithm": "HMAC-SHA256" if key is not None else "SHA256-MANIFEST-SEAL",
    }
    payload = _receipt_payload(unsigned)
    manifest = _sha256_hex(payload)
    signature = hmac.new(key, payload, hashlib.sha256).hexdigest() if key is not None else manifest
    receipt = NASPromotionReceipt(manifest_sha256=manifest, signature=signature, **unsigned)

    paths: dict[str, str] = {}
    if out_dir is not None:
        for fname, blob in blobs.items():
            target = out_dir / fname
            _atomic_write_bytes(target, blob)
            paths[fname] = str(target)
        _atomic_write_bytes(out_dir / "promotion_receipt.json", (json.dumps(receipt.to_dict(), sort_keys=True, indent=2) + "\n").encode("utf-8"))
        paths["promotion_receipt.json"] = str(out_dir / "promotion_receipt.json")
    return MergedLoRAResult(merged=merged, sign_audits=audits, refusal_reports=reports, receipt=receipt, artifact_paths=paths)
