"""CERE subsystem #19 ``cere/reconstruct`` -- capability reconstruction.

Real, numerically exact tooling to decide *how* a capability should be
re-expressed (original neural weights, low-rank SVD, closed-form math, symbolic
algorithm, hybrid, distilled adapter) and to compare the candidate
reconstructions on a fail-closed, six-objective Pareto frontier.

Standalone: depends only on numpy + stdlib.  ``spine`` is imported lazily and
optionally; when present, a summary event is emitted, otherwise nothing happens.
All timestamps are US Eastern (``%Y-%m-%d %H:%M:%S %Z``); UTC is never emitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, IntEnum
from typing import Any, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:  # optional composition with the shared spine (merged by a parallel PR)
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover - exercised implicitly when standalone
    _spine = None

_ET = ZoneInfo("America/New_York")
_TS_FMT = "%Y-%m-%d %H:%M:%S %Z"
SUBSYSTEM_ID = "cere/reconstruct"


def _now_et() -> str:
    return datetime.now(_ET).strftime(_TS_FMT)


def _emit(event_type: str, payload: Mapping[str, Any]) -> bool:
    """Best-effort spine emission; never raises, returns whether it was delivered."""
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


class ReconstructionKind(str, Enum):
    ORIGINAL_NEURAL = "original_neural"
    LOW_RANK_SVD = "low_rank_svd"
    MATHEMATICAL_FUNCTION = "mathematical_function"
    SYMBOLIC_ALGORITHM = "symbolic_algorithm"
    HYBRID_NEURAL_SYMBOLIC = "hybrid_neural_symbolic"
    DISTILLED_ADAPTER = "distilled_adapter"


class PortabilityTier(IntEnum):
    """Higher means more portable across models / runtimes."""

    WEIGHT_LOCKED = 1
    ADAPTER_PORTABLE = 2
    HYBRID_RUNTIME = 3
    MATHEMATICAL_FORM = 4
    SYMBOLIC_PURE = 5


# --------------------------------------------------------------------------- #
# SVD low-rank reconstruction
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class SVDReconstructionResult:
    rank: int
    full_rank: int
    spectral_energy_retained: float
    frobenius_error: float
    relative_frobenius_error: float
    theoretical_tail_error: float
    original_params: int
    reconstructed_params: int
    compression_ratio: float
    reconstructed_matrix: np.ndarray
    u_factor: np.ndarray
    s_values: np.ndarray
    vt_factor: np.ndarray
    timestamp_et: str

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "rank": self.rank,
            "full_rank": self.full_rank,
            "spectral_energy_retained": self.spectral_energy_retained,
            "frobenius_error": self.frobenius_error,
            "relative_frobenius_error": self.relative_frobenius_error,
            "theoretical_tail_error": self.theoretical_tail_error,
            "original_params": self.original_params,
            "reconstructed_params": self.reconstructed_params,
            "compression_ratio": self.compression_ratio,
            "timestamp_et": self.timestamp_et,
        }
        if include_arrays:
            d["reconstructed_matrix"] = self.reconstructed_matrix.tolist()
            d["u_factor"] = self.u_factor.tolist()
            d["s_values"] = self.s_values.tolist()
            d["vt_factor"] = self.vt_factor.tolist()
        return d


def svd_low_rank_reconstruct(
    weight_matrix: np.ndarray,
    rank: Optional[int] = None,
    min_energy_retention: Optional[float] = None,
) -> SVDReconstructionResult:
    """Truncated-SVD reconstruction at an explicit rank OR the minimal rank that
    retains ``min_energy_retention`` of the squared spectral energy.

    Exactly one of ``rank`` / ``min_energy_retention`` must be given.
    """
    try:
        w = np.asarray(weight_matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"weight_matrix is not numeric: {exc}") from exc
    if w.ndim != 2:
        raise ValueError(f"weight_matrix must be 2-D, got ndim={w.ndim}")
    if w.size == 0:
        raise ValueError("weight_matrix must be non-empty")
    if not np.all(np.isfinite(w)):
        raise ValueError("weight_matrix contains NaN/Inf")
    if (rank is None) == (min_energy_retention is None):
        raise ValueError("specify exactly one of rank or min_energy_retention")

    m, n = w.shape
    full_rank = min(m, n)
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    energy = s**2
    total = float(np.sum(energy))

    if rank is not None:
        if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
            raise ValueError("rank must be an integer")
        r = int(rank)
        if not 1 <= r <= full_rank:
            raise ValueError(f"rank must be in [1, {full_rank}], got {r}")
    else:
        if isinstance(min_energy_retention, bool):
            raise ValueError("min_energy_retention must be a real number, not bool")
        target = float(min_energy_retention)  # type: ignore[arg-type]
        if not math.isfinite(target) or not 0.0 < target <= 1.0:
            raise ValueError("min_energy_retention must be in (0, 1]")
        if total == 0.0:
            r = 1  # all-zero matrix: any rank retains everything; take the minimum
        else:
            cum = np.cumsum(energy) / total
            hit = np.nonzero(cum >= target - 1e-12)[0]
            r = int(hit[0]) + 1 if hit.size else full_rank

    w_hat = (u[:, :r] * s[:r]) @ vt[:r, :]
    retained = 1.0 if total == 0.0 else float(np.sum(energy[:r]) / total)
    fro_err = float(np.linalg.norm(w - w_hat, ord="fro"))
    w_norm = float(np.linalg.norm(w, ord="fro"))
    rel_err = 0.0 if w_norm == 0.0 else fro_err / w_norm
    tail = float(np.sqrt(np.sum(energy[r:])))
    original_params = m * n
    reconstructed_params = r * (m + n)
    result = SVDReconstructionResult(
        rank=r,
        full_rank=full_rank,
        spectral_energy_retained=retained,
        frobenius_error=fro_err,
        relative_frobenius_error=rel_err,
        theoretical_tail_error=tail,
        original_params=original_params,
        reconstructed_params=reconstructed_params,
        compression_ratio=original_params / max(1, reconstructed_params),
        reconstructed_matrix=w_hat,
        u_factor=u[:, :r].copy(),
        s_values=s[:r].copy(),
        vt_factor=vt[:r, :].copy(),
        timestamp_et=_now_et(),
    )
    _emit(
        "cere/reconstruct.svd",
        {"subsystem": SUBSYSTEM_ID, **result.to_dict(), "timestamp_et": result.timestamp_et},
    )
    return result


# --------------------------------------------------------------------------- #
# Candidates and comparison
# --------------------------------------------------------------------------- #
def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v}")
    return v


@dataclass(frozen=True)
class ReconstructionCandidate:
    candidate_id: str
    capability_id: str
    kind: ReconstructionKind
    held_out_score: float
    generalization_score: float
    portability_tier: PortabilityTier
    param_count: int
    latency_ms: float
    cost_usd: float
    spectral_energy_retained: Optional[float] = None
    reconstruction_error: Optional[float] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise ValueError("candidate_id must be a non-empty string")
        if not isinstance(self.capability_id, str) or not self.capability_id:
            raise ValueError("capability_id must be a non-empty string")
        object.__setattr__(self, "kind", ReconstructionKind(self.kind))
        object.__setattr__(self, "portability_tier", PortabilityTier(self.portability_tier))
        object.__setattr__(self, "held_out_score", _finite("held_out_score", self.held_out_score))
        object.__setattr__(
            self, "generalization_score", _finite("generalization_score", self.generalization_score)
        )
        if isinstance(self.param_count, bool) or not isinstance(self.param_count, (int, np.integer)):
            raise ValueError("param_count must be an integer")
        object.__setattr__(self, "param_count", int(self.param_count))
        if self.param_count < 0:
            raise ValueError("param_count must be non-negative")
        lat = _finite("latency_ms", self.latency_ms)
        cost = _finite("cost_usd", self.cost_usd)
        if lat < 0 or cost < 0:
            raise ValueError("latency_ms and cost_usd must be non-negative")
        object.__setattr__(self, "latency_ms", lat)
        object.__setattr__(self, "cost_usd", cost)
        if self.spectral_energy_retained is not None:
            e = _finite("spectral_energy_retained", self.spectral_energy_retained)
            if not 0.0 <= e <= 1.0 + 1e-9:
                raise ValueError("spectral_energy_retained must be in [0, 1]")
            object.__setattr__(self, "spectral_energy_retained", e)
        if self.reconstruction_error is not None:
            err = _finite("reconstruction_error", self.reconstruction_error)
            if err < 0:
                raise ValueError("reconstruction_error must be non-negative")
            object.__setattr__(self, "reconstruction_error", err)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "capability_id": self.capability_id,
            "kind": self.kind.value,
            "held_out_score": self.held_out_score,
            "generalization_score": self.generalization_score,
            "portability_tier": int(self.portability_tier),
            "param_count": self.param_count,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "spectral_energy_retained": self.spectral_energy_retained,
            "reconstruction_error": self.reconstruction_error,
            "metadata": dict(self.metadata),
        }


# (name, higher_is_better, accessor)
_OBJECTIVES: tuple[tuple[str, bool], ...] = (
    ("held_out_score", True),
    ("generalization_score", True),
    ("portability_tier", True),
    ("param_count", False),
    ("latency_ms", False),
    ("cost_usd", False),
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "held_out_score": 0.30,
    "generalization_score": 0.25,
    "portability_tier": 0.15,
    "param_count": 0.10,
    "latency_ms": 0.10,
    "cost_usd": 0.10,
}


def _obj_vector(c: ReconstructionCandidate) -> tuple[float, ...]:
    """Objective vector oriented so that larger is always better."""
    return (
        c.held_out_score,
        c.generalization_score,
        float(int(c.portability_tier)),
        -float(c.param_count),
        -c.latency_ms,
        -c.cost_usd,
    )


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_frontier(candidates: Sequence[ReconstructionCandidate]) -> list[ReconstructionCandidate]:
    """Exact non-dominated set under the six objectives (O(n^2))."""
    vecs = [_obj_vector(c) for c in candidates]
    out = []
    for i, c in enumerate(candidates):
        if not any(j != i and _dominates(vecs[j], vecs[i]) for j in range(len(candidates))):
            out.append(c)
    return out


def _normalise_weights(weights: Optional[Mapping[str, float]]) -> dict[str, float]:
    if weights is None:
        return dict(DEFAULT_WEIGHTS)
    names = {n for n, _ in _OBJECTIVES}
    unknown = set(weights) - names
    if unknown:
        raise ValueError(f"unknown objective weights: {sorted(unknown)}")
    w = {n: _finite(f"weight[{n}]", weights.get(n, 0.0)) for n in names}
    if any(v < 0 for v in w.values()):
        raise ValueError("weights must be non-negative")
    total = sum(w.values())
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    return {n: v / total for n, v in w.items()}


@dataclass(frozen=True)
class ReconstructionComparisonReport:
    capability_id: str
    feasible: bool
    winner: Optional[ReconstructionCandidate]
    eligible_ids: tuple[str, ...]
    rejected: Mapping[str, tuple[str, ...]]
    pareto_frontier_ids: tuple[str, ...]
    utilities: Mapping[str, float]
    ranking: tuple[str, ...]
    weights: Mapping[str, float]
    min_held_out_score: float
    min_generalization_score: float
    min_retention_vs_original: Optional[float]
    original_baseline_score: Optional[float]
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": SUBSYSTEM_ID,
            "capability_id": self.capability_id,
            "feasible": self.feasible,
            "winner": None if self.winner is None else self.winner.to_dict(),
            "eligible_ids": list(self.eligible_ids),
            "rejected": {k: list(v) for k, v in self.rejected.items()},
            "pareto_frontier_ids": list(self.pareto_frontier_ids),
            "utilities": dict(self.utilities),
            "ranking": list(self.ranking),
            "weights": dict(self.weights),
            "min_held_out_score": self.min_held_out_score,
            "min_generalization_score": self.min_generalization_score,
            "min_retention_vs_original": self.min_retention_vs_original,
            "original_baseline_score": self.original_baseline_score,
            "timestamp_et": self.timestamp_et,
        }


def compare_reconstructions(
    candidates: Sequence[ReconstructionCandidate],
    min_held_out_score: float = 0.0,
    min_generalization_score: float = 0.0,
    min_retention_vs_original: Optional[float] = None,
    weights: Optional[Mapping[str, float]] = None,
) -> ReconstructionComparisonReport:
    """Quality-floor filter -> 6-objective Pareto frontier -> weighted-utility winner.

    Fail-closed: candidates below any floor are never eligible; if none remain,
    ``feasible=False`` and ``winner=None``.
    """
    cands = list(candidates)
    if not cands:
        raise ValueError("candidates must be non-empty")
    ids = [c.candidate_id for c in cands]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate_id values must be unique")
    caps = {c.capability_id for c in cands}
    if len(caps) != 1:
        raise ValueError(f"all candidates must share one capability_id, got {sorted(caps)}")
    min_ho = _finite("min_held_out_score", min_held_out_score)
    min_gen = _finite("min_generalization_score", min_generalization_score)
    if min_retention_vs_original is not None:
        min_ret = _finite("min_retention_vs_original", min_retention_vs_original)
        if min_ret <= 0:
            raise ValueError("min_retention_vs_original must be > 0")
    else:
        min_ret = None
    w = _normalise_weights(weights)

    originals = [c for c in cands if c.kind is ReconstructionKind.ORIGINAL_NEURAL]
    baseline_score = max((c.held_out_score for c in originals), default=None)

    rejected: dict[str, tuple[str, ...]] = {}
    eligible: list[ReconstructionCandidate] = []
    for c in cands:
        reasons = []
        if c.held_out_score < min_ho:
            reasons.append(f"held_out_score {c.held_out_score:.6g} < floor {min_ho:.6g}")
        if c.generalization_score < min_gen:
            reasons.append(
                f"generalization_score {c.generalization_score:.6g} < floor {min_gen:.6g}"
            )
        if min_ret is not None and baseline_score is not None:
            need = min_ret * baseline_score
            if c.held_out_score < need - 1e-12:
                reasons.append(
                    f"held_out_score {c.held_out_score:.6g} < {min_ret:.6g} x original "
                    f"{baseline_score:.6g} = {need:.6g}"
                )
        if reasons:
            rejected[c.candidate_id] = tuple(reasons)
        else:
            eligible.append(c)

    front = pareto_frontier(eligible)
    utilities: dict[str, float] = {}
    if eligible:
        vecs = {c.candidate_id: _obj_vector(c) for c in eligible}
        lo = [min(v[i] for v in vecs.values()) for i in range(6)]
        hi = [max(v[i] for v in vecs.values()) for i in range(6)]
        names = [n for n, _ in _OBJECTIVES]
        for c in front:
            v = vecs[c.candidate_id]
            u = 0.0
            for i, name in enumerate(names):
                span = hi[i] - lo[i]
                norm = 1.0 if span == 0.0 else (v[i] - lo[i]) / span
                u += w[name] * norm
            utilities[c.candidate_id] = u
    ranking = tuple(sorted(utilities, key=lambda cid: (-utilities[cid], cid)))
    winner = None
    if ranking:
        winner = next(c for c in cands if c.candidate_id == ranking[0])

    report = ReconstructionComparisonReport(
        capability_id=next(iter(caps)),
        feasible=winner is not None,
        winner=winner,
        eligible_ids=tuple(c.candidate_id for c in eligible),
        rejected=rejected,
        pareto_frontier_ids=tuple(c.candidate_id for c in front),
        utilities=utilities,
        ranking=ranking,
        weights=w,
        min_held_out_score=min_ho,
        min_generalization_score=min_gen,
        min_retention_vs_original=min_ret,
        original_baseline_score=baseline_score,
        timestamp_et=_now_et(),
    )
    _emit("cere/reconstruct.compare", report.to_dict())
    return report


__all__ = [
    "PortabilityTier",
    "ReconstructionCandidate",
    "ReconstructionComparisonReport",
    "ReconstructionKind",
    "SVDReconstructionResult",
    "compare_reconstructions",
    "pareto_frontier",
    "svd_low_rank_reconstruct",
]
