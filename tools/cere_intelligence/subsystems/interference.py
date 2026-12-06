"""CERE subsystem #21 ``cere/interference`` -- merge interference gating.

Measures sign conflict, cosine interference, multi-way cancellation and task
regressions (n10) between capability deltas, and exposes a fail-closed
``CompatibilityMatrix`` that blocks destructive merges.

Standalone (numpy + stdlib).  ``spine`` is optional and imported lazily.
All timestamps are US Eastern; UTC is never emitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:  # optional composition with the shared spine (merged by a parallel PR)
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover
    _spine = None

_ET = ZoneInfo("America/New_York")
_TS_FMT = "%Y-%m-%d %H:%M:%S %Z"
SUBSYSTEM_ID = "cere/interference"


def _now_et() -> str:
    return datetime.now(_ET).strftime(_TS_FMT)


def _emit(event_type: str, payload: Mapping[str, Any]) -> bool:
    sp = _spine
    if sp is None:
        return False
    fn = getattr(sp, "emit_event", None) or getattr(sp, "emit", None)
    if not callable(fn):
        return False
    try:
        fn(event_type, dict(payload))
    except Exception:
        return False
    return True


class PrecisionDtype(str, Enum):
    FP32 = "FP32"
    BF16 = "BF16"
    FP16 = "FP16"
    FP8 = "FP8"
    INT8 = "INT8"
    INT4 = "INT4"
    SYMBOLIC = "SYMBOLIC"


_FLOAT_FULL = {PrecisionDtype.FP32, PrecisionDtype.BF16, PrecisionDtype.FP16}
_QUANT = {PrecisionDtype.FP8, PrecisionDtype.INT8, PrecisionDtype.INT4}


def _as_finite(name: str, x: Any) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not numeric: {exc}") from exc
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf")
    return a


# --------------------------------------------------------------------------- #
# sign conflict / cosine
# --------------------------------------------------------------------------- #
def compute_sign_conflict_rate(delta_a: np.ndarray, delta_b: np.ndarray, eps: float = 1e-12) -> float:
    """Fraction of mutually active coordinates (|a|>eps and |b|>eps) with opposite sign."""
    a = _as_finite("delta_a", delta_a)
    b = _as_finite("delta_b", delta_b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if isinstance(eps, bool) or not isinstance(eps, (int, float, np.integer, np.floating)):
        raise TypeError("eps must be a real number, not bool/other")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and >= 0")
    active = (np.abs(a) > eps) & (np.abs(b) > eps)
    n = int(np.sum(active))
    if n == 0:
        return 0.0
    return float(np.sum(np.sign(a[active]) != np.sign(b[active])) / n)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0  # a zero delta interferes with nothing
    return float(np.clip(np.dot(a.ravel(), b.ravel()) / (na * nb), -1.0, 1.0))


@dataclass(frozen=True, eq=False)
class CosineInterferenceReport:
    names: tuple[str, ...]
    cosine_matrix: np.ndarray
    sign_conflict_matrix: np.ndarray
    worst_negative_cosine_pair: Optional[tuple[str, str]]
    worst_negative_cosine: Optional[float]
    worst_sign_conflict_pair: Optional[tuple[str, str]]
    worst_sign_conflict_rate: Optional[float]
    norm_preservation_ratio: float
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": SUBSYSTEM_ID,
            "names": list(self.names),
            "cosine_matrix": self.cosine_matrix.tolist(),
            "sign_conflict_matrix": self.sign_conflict_matrix.tolist(),
            "worst_negative_cosine_pair": list(self.worst_negative_cosine_pair)
            if self.worst_negative_cosine_pair else None,
            "worst_negative_cosine": self.worst_negative_cosine,
            "worst_sign_conflict_pair": list(self.worst_sign_conflict_pair)
            if self.worst_sign_conflict_pair else None,
            "worst_sign_conflict_rate": self.worst_sign_conflict_rate,
            "norm_preservation_ratio": self.norm_preservation_ratio,
            "timestamp_et": self.timestamp_et,
        }


def compute_cosine_interference_matrix(named_deltas: Mapping[str, np.ndarray]) -> CosineInterferenceReport:
    if not named_deltas:
        raise ValueError("named_deltas must contain at least one delta")
    names = tuple(named_deltas)
    arrs = [_as_finite(f"delta[{n}]", named_deltas[n]) for n in names]
    shape = arrs[0].shape
    for n, a in zip(names, arrs):
        if a.shape != shape:
            raise ValueError(f"delta[{n}] shape {a.shape} != {shape}")
    k = len(names)
    cos = np.eye(k)
    sc = np.zeros((k, k))
    for i in range(k):
        cos[i, i] = 1.0 if np.linalg.norm(arrs[i]) > 0 else 0.0
        for j in range(i + 1, k):
            cos[i, j] = cos[j, i] = _cosine(arrs[i], arrs[j])
            sc[i, j] = sc[j, i] = compute_sign_conflict_rate(arrs[i], arrs[j])

    worst_cos_pair = worst_cos = worst_sc_pair = worst_sc = None
    for i in range(k):
        for j in range(i + 1, k):
            if cos[i, j] < 0 and (worst_cos is None or cos[i, j] < worst_cos):
                worst_cos, worst_cos_pair = float(cos[i, j]), (names[i], names[j])
            if sc[i, j] > 0 and (worst_sc is None or sc[i, j] > worst_sc):
                worst_sc, worst_sc_pair = float(sc[i, j]), (names[i], names[j])

    norm_sum = float(sum(np.linalg.norm(a) for a in arrs))
    ratio = 1.0 if norm_sum == 0.0 else float(np.linalg.norm(np.sum(arrs, axis=0)) / norm_sum)
    rep = CosineInterferenceReport(
        names=names, cosine_matrix=cos, sign_conflict_matrix=sc,
        worst_negative_cosine_pair=worst_cos_pair, worst_negative_cosine=worst_cos,
        worst_sign_conflict_pair=worst_sc_pair, worst_sign_conflict_rate=worst_sc,
        norm_preservation_ratio=min(1.0, ratio), timestamp_et=_now_et(),
    )
    _emit("cere/interference.cosine", rep.to_dict())
    return rep


# --------------------------------------------------------------------------- #
# task degradation (n10)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TaskDegradationReport:
    n11: int
    n10: int
    n01: int
    n00: int
    degradation_rate: float
    regressed_tasks: tuple[str, ...]
    gained_tasks: tuple[str, ...]
    max_allowed_n10: int
    blocked: bool
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": SUBSYSTEM_ID, "n11": self.n11, "n10": self.n10, "n01": self.n01,
            "n00": self.n00, "degradation_rate": self.degradation_rate,
            "regressed_tasks": list(self.regressed_tasks),
            "gained_tasks": list(self.gained_tasks),
            "max_allowed_n10": self.max_allowed_n10, "blocked": self.blocked,
            "timestamp_et": self.timestamp_et,
        }


def evaluate_task_degradation(
    baseline_outcomes: Mapping[str, bool],
    merged_outcomes: Mapping[str, bool],
    max_allowed_n10: int = 0,
) -> TaskDegradationReport:
    if not baseline_outcomes or not merged_outcomes:
        raise ValueError("outcome maps must be non-empty")
    if set(baseline_outcomes) != set(merged_outcomes):
        diff = sorted(set(baseline_outcomes) ^ set(merged_outcomes))
        raise ValueError(f"task sets differ: {diff}")
    if isinstance(max_allowed_n10, bool) or not isinstance(max_allowed_n10, int) or max_allowed_n10 < 0:
        raise ValueError("max_allowed_n10 must be a non-negative int")
    for src in (baseline_outcomes, merged_outcomes):
        for t, v in src.items():
            if not isinstance(v, (bool, np.bool_)):
                raise ValueError(f"outcome for task '{t}' must be bool, got {v!r}")
    n11 = n10 = n01 = n00 = 0
    regressed, gained = [], []
    for t in sorted(baseline_outcomes):
        b, m = bool(baseline_outcomes[t]), bool(merged_outcomes[t])
        if b and m:
            n11 += 1
        elif b and not m:
            n10 += 1
            regressed.append(t)
        elif not b and m:
            n01 += 1
            gained.append(t)
        else:
            n00 += 1
    rep = TaskDegradationReport(
        n11=n11, n10=n10, n01=n01, n00=n00,
        degradation_rate=n10 / max(1, n11 + n10),
        regressed_tasks=tuple(regressed), gained_tasks=tuple(gained),
        max_allowed_n10=max_allowed_n10, blocked=n10 > max_allowed_n10,
        timestamp_et=_now_et(),
    )
    _emit("cere/interference.task_degradation", rep.to_dict())
    return rep


# --------------------------------------------------------------------------- #
# compatibility matrix
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class CapabilityProfile:
    capability_id: str
    precision: PrecisionDtype
    routing_namespace: str
    target_modules: tuple[str, ...]
    delta: Optional[np.ndarray] = None
    task_outcomes: Optional[Mapping[str, bool]] = None
    dequantized: bool = False  # True if the delta has been dequantized to a float basis

    def __post_init__(self) -> None:
        if not isinstance(self.capability_id, str) or not self.capability_id:
            raise ValueError("capability_id must be a non-empty string")
        object.__setattr__(self, "precision", PrecisionDtype(self.precision))
        if not isinstance(self.routing_namespace, str) or not self.routing_namespace:
            raise ValueError("routing_namespace must be a non-empty string")
        object.__setattr__(self, "target_modules", tuple(self.target_modules))


@dataclass(frozen=True)
class PairCompatibility:
    a: str
    b: str
    compatible: bool
    reasons: tuple[str, ...]
    sign_conflict_rate: Optional[float]
    cosine_similarity: Optional[float]


@dataclass(frozen=True)
class MergeGateDecision:
    allowed: bool
    capability_ids: tuple[str, ...]
    blocking_reasons: tuple[str, ...]
    pair_results: tuple[PairCompatibility, ...]
    norm_preservation_ratio: Optional[float]
    task_degradation: Optional[TaskDegradationReport]
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": SUBSYSTEM_ID,
            "allowed": self.allowed,
            "capability_ids": list(self.capability_ids),
            "blocking_reasons": list(self.blocking_reasons),
            "pair_results": [
                {"a": p.a, "b": p.b, "compatible": p.compatible, "reasons": list(p.reasons),
                 "sign_conflict_rate": p.sign_conflict_rate,
                 "cosine_similarity": p.cosine_similarity}
                for p in self.pair_results
            ],
            "norm_preservation_ratio": self.norm_preservation_ratio,
            "task_degradation": None if self.task_degradation is None
            else self.task_degradation.to_dict(),
            "timestamp_et": self.timestamp_et,
        }


def precision_pair_problem(a: PrecisionDtype, b: PrecisionDtype, dequantized: bool = False) -> Optional[str]:
    """Return why two precisions cannot be weight-merged directly, or None."""
    if a == b:
        return None
    if PrecisionDtype.SYMBOLIC in (a, b):
        return f"{a.value} cannot be weight-merged with {b.value} (symbolic vs dense)"
    if a in _FLOAT_FULL and b in _FLOAT_FULL:
        return None
    if {a, b} == {PrecisionDtype.INT4, PrecisionDtype.FP32} and not dequantized:
        return "INT4 + FP32 requires explicit dequantization"
    if (a in _QUANT) != (b in _QUANT) and not dequantized:
        return f"{a.value} + {b.value}: quantized/float mismatch requires dequantization"
    if a in _QUANT and b in _QUANT and not dequantized:
        return f"{a.value} + {b.value}: mismatched quantization formats"
    return None


class CompatibilityMatrix:
    """Registry + fail-closed pairwise/group merge gate."""

    def __init__(
        self,
        max_sign_conflict_rate: float = 0.35,
        min_cosine_similarity: float = -0.15,
        max_allowed_n10: int = 0,
    ) -> None:
        for n, v in (("max_sign_conflict_rate", max_sign_conflict_rate),
                     ("min_cosine_similarity", min_cosine_similarity)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{n} must be a finite number")
        if not 0.0 <= max_sign_conflict_rate <= 1.0:
            raise ValueError("max_sign_conflict_rate must be in [0, 1]")
        if not -1.0 <= min_cosine_similarity <= 1.0:
            raise ValueError("min_cosine_similarity must be in [-1, 1]")
        if isinstance(max_allowed_n10, bool) or not isinstance(max_allowed_n10, int) or max_allowed_n10 < 0:
            raise ValueError("max_allowed_n10 must be a non-negative int")
        self.max_sign_conflict_rate = float(max_sign_conflict_rate)
        self.min_cosine_similarity = float(min_cosine_similarity)
        self.max_allowed_n10 = max_allowed_n10
        self._profiles: dict[str, CapabilityProfile] = {}

    def register(self, profile: CapabilityProfile) -> None:
        if profile.capability_id in self._profiles:
            raise ValueError(f"capability '{profile.capability_id}' already registered")
        self._profiles[profile.capability_id] = profile

    def get(self, capability_id: str) -> Optional[CapabilityProfile]:
        return self._profiles.get(capability_id)

    def _pair(self, pa: CapabilityProfile, pb: CapabilityProfile) -> PairCompatibility:
        reasons: list[str] = []
        # Every quantized participant must itself be dequantized; a float partner
        # needs no dequantization.  One dequantized side never excuses the other.
        dq = (pa.precision not in _QUANT or pa.dequantized) and (
            pb.precision not in _QUANT or pb.dequantized
        )
        prob = precision_pair_problem(pa.precision, pb.precision, dq)
        if prob:
            reasons.append(f"precision: {prob}")
        if pa.routing_namespace == pb.routing_namespace:
            reasons.append(f"routing: namespace collision '{pa.routing_namespace}'")
        if pa.target_modules and pb.target_modules and set(pa.target_modules) != set(pb.target_modules):
            reasons.append(
                "target_modules: incompatible adapter targets "
                f"{sorted(pa.target_modules)} vs {sorted(pb.target_modules)}"
            )
        sc = cs = None
        if pa.delta is not None and pb.delta is not None:
            try:
                a = _as_finite(f"delta[{pa.capability_id}]", pa.delta)
                b = _as_finite(f"delta[{pb.capability_id}]", pb.delta)
                if a.shape != b.shape:
                    reasons.append(f"delta shape mismatch {a.shape} vs {b.shape}")
                else:
                    sc = compute_sign_conflict_rate(a, b)
                    cs = _cosine(a, b)
                    if sc > self.max_sign_conflict_rate:
                        reasons.append(
                            f"sign conflict {sc:.4f} > max {self.max_sign_conflict_rate:.4f}"
                        )
                    if cs < self.min_cosine_similarity:
                        reasons.append(
                            f"cosine {cs:.4f} < min {self.min_cosine_similarity:.4f}"
                        )
            except ValueError as exc:
                reasons.append(f"invalid delta: {exc}")
        return PairCompatibility(pa.capability_id, pb.capability_id, not reasons,
                                 tuple(reasons), sc, cs)

    def pairwise(self, capability_ids: Sequence[str]) -> list[PairCompatibility]:
        out = []
        ids = list(capability_ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                out.append(self._pair(self._profiles[ids[i]], self._profiles[ids[j]]))
        return out

    def check_merge_allowed(
        self,
        capability_ids: Sequence[str],
        baseline_outcomes: Optional[Mapping[str, Mapping[str, bool]]] = None,
        merged_outcomes: Optional[Mapping[str, bool]] = None,
    ) -> MergeGateDecision:
        """Fail-closed gate.  ``baseline_outcomes`` maps capability_id -> per-task
        bools for each source (falls back to the profile's ``task_outcomes``); a
        task regresses if ANY source solved it and the merged model did not."""
        ids = tuple(capability_ids) if capability_ids is not None else ()
        blocking: list[str] = []
        pairs: list[PairCompatibility] = []
        ratio: Optional[float] = None
        degradation: Optional[TaskDegradationReport] = None

        if len(ids) < 2:
            blocking.append("a merge needs at least two capabilities")
        if len(set(ids)) != len(ids):
            blocking.append("duplicate capability ids in merge request")
        unknown = [c for c in ids if c not in self._profiles]
        if unknown:
            blocking.append(f"unregistered capabilities: {sorted(set(unknown))}")

        if not unknown and len(set(ids)) == len(ids) and len(ids) >= 2:
            pairs = self.pairwise(ids)
            for p in pairs:
                for r in p.reasons:
                    blocking.append(f"{p.a} x {p.b}: {r}")
            deltas = {c: self._profiles[c].delta for c in ids if self._profiles[c].delta is not None}
            if len(deltas) == len(ids):
                try:
                    ratio = compute_cosine_interference_matrix(deltas).norm_preservation_ratio
                except ValueError as exc:
                    blocking.append(f"invalid deltas: {exc}")
            if merged_outcomes is not None:
                sources: dict[str, Mapping[str, bool]] = {}
                for c in ids:
                    o = baseline_outcomes.get(c) if baseline_outcomes is not None else None
                    if o is None:
                        o = self._profiles[c].task_outcomes
                    if o is None:
                        blocking.append(f"no baseline task outcomes for '{c}' to verify n10")
                    else:
                        sources[c] = o
                if len(sources) == len(ids):
                    try:
                        ref_tasks: Optional[set] = None
                        for c, s in sources.items():
                            if not s:
                                raise ValueError(f"baseline outcomes for '{c}' are empty")
                            if ref_tasks is None:
                                ref_tasks = set(s)
                            elif set(s) != ref_tasks:
                                raise ValueError(
                                    f"task set of '{c}' differs from other sources: "
                                    f"{sorted(set(s) ^ ref_tasks, key=str)}"
                                )
                            for t, v in s.items():
                                if not isinstance(v, (bool, np.bool_)):
                                    raise ValueError(
                                        f"outcome for task '{t}' of '{c}' must be bool, got {v!r}"
                                    )
                        union = {
                            t: any(bool(s[t]) for s in sources.values())
                            for t in sorted(ref_tasks, key=str)  # type: ignore[arg-type]
                        }
                        degradation = evaluate_task_degradation(
                            union, merged_outcomes, self.max_allowed_n10
                        )
                        if degradation.blocked:
                            blocking.append(
                                f"n10={degradation.n10} > max_allowed_n10={self.max_allowed_n10}; "
                                f"regressed: {list(degradation.regressed_tasks)}"
                            )
                    except ValueError as exc:
                        blocking.append(f"task outcome check failed: {exc}")
            elif baseline_outcomes is not None:
                blocking.append("baseline_outcomes supplied without merged_outcomes")

        decision = MergeGateDecision(
            allowed=not blocking, capability_ids=ids, blocking_reasons=tuple(blocking),
            pair_results=tuple(pairs), norm_preservation_ratio=ratio,
            task_degradation=degradation, timestamp_et=_now_et(),
        )
        _emit("cere/interference.merge_gate", decision.to_dict())
        return decision


__all__ = [
    "CapabilityProfile",
    "CompatibilityMatrix",
    "CosineInterferenceReport",
    "MergeGateDecision",
    "PairCompatibility",
    "PrecisionDtype",
    "TaskDegradationReport",
    "compute_cosine_interference_matrix",
    "compute_sign_conflict_rate",
    "evaluate_task_degradation",
    "precision_pair_problem",
]
