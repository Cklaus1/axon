"""#25 ``cere/plasticity`` — Intelligence Plasticity.

Anchored to the empirical Hy4 law (``five_arm_knowledge_modularity_lab.py``):
RL-induced change peaks at layer 55 of 78, concentrated in the upper-35% band
(L51..L77), with effective rank ~2.14 and a hyper-connection plasticity prior of
3.19.  Provides an exact diagonal EWC penalty, a per-layer plasticity profile, a
minimal-parameter edit planner, and an exact retention/adaptation Pareto frontier.

Standalone: standard library + numpy.  ``spine`` is imported lazily.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy / optional
    from . import spine as _spine
except ImportError:  # pragma: no cover
    _spine = None

SUBSYSTEM_ID = "cere/plasticity"
SUBSYSTEM_NUMBER = 25
SPINE_AVAILABLE = _spine is not None
ET_ZONE = ZoneInfo("America/New_York")

HY4_PEAK_RL_LAYER = 55
HY4_TOTAL_LAYERS = 78
HY4_PEAK_RELATIVE_DEPTH = 55 / 78
HY4_UPPER_BAND_FRACTION = 0.35
HY4_EFFECTIVE_RANK = 2.14
HY4_HYPER_CONNECTION_PLASTICITY_PRIOR = 3.19

MIN_RANK = 1
MAX_RANK = 16
_DEPTH_SIGMA = 0.12
DEFAULT_LAMBDAS: tuple[float, ...] = (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0)


def now_et_iso() -> str:
    return datetime.now(ET_ZONE).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Hy4 band (identical to five_arm_knowledge_modularity_lab.select_upper_35_layer_band)
# ---------------------------------------------------------------------------
def select_upper_35_layer_band(num_layers: int, fraction: float = HY4_UPPER_BAND_FRACTION) -> list[int]:
    """Top ``fraction`` of the stack: 24 -> L16..23, 78 -> L51..77 (ceil start)."""
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("num_layers must be an integer >= 1")
    if not (0.0 < fraction <= 1.0):
        raise ValueError("fraction must satisfy 0 < fraction <= 1")
    start = math.ceil(num_layers * (1.0 - fraction))
    start = max(0, min(num_layers - 1, start))
    return list(range(start, num_layers))


# ---------------------------------------------------------------------------
# EWC
# ---------------------------------------------------------------------------
def compute_ewc_penalty(
    theta_new: np.ndarray,
    theta_star: np.ndarray,
    fisher_diag: np.ndarray,
    ewc_lambda: float = 1.0,
) -> float:
    """Diagonal EWC penalty ``0.5 * λ * Σ F_i (θ_i - θ*_i)^2`` (fail-closed validation)."""
    a = np.asarray(theta_new, dtype=np.float64)
    b = np.asarray(theta_star, dtype=np.float64)
    f = np.asarray(fisher_diag, dtype=np.float64)
    if a.shape != b.shape or a.shape != f.shape:
        raise ValueError(f"shape mismatch: theta_new{a.shape}, theta_star{b.shape}, fisher{f.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(f))):
        raise ValueError("EWC inputs must be finite")
    if np.any(f < 0.0):
        raise ValueError("fisher_diag must be >= 0")
    if not math.isfinite(ewc_lambda) or ewc_lambda < 0.0:
        raise ValueError("ewc_lambda must be finite and >= 0")
    return float(0.5 * ewc_lambda * np.sum(f * (a - b) ** 2))


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LayerPlasticity:
    layer_idx: int
    relative_depth: float
    in_upper_35_band: bool
    hy4_depth_prior: float
    fisher_importance: float
    ewc_stiffness: float
    plasticity_score: float
    forgetting_risk: float
    recommended_rank: int


@dataclass
class PlasticityProfile:
    num_layers: int
    layers: tuple[LayerPlasticity, ...]
    upper_band: tuple[int, ...]
    peak_layer: int
    base_ewc_lambda: float
    fisher_source: str
    timestamp_et: str = field(default_factory=now_et_iso)
    subsystem_id: str = SUBSYSTEM_ID
    subsystem_number: int = SUBSYSTEM_NUMBER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _per_layer_vector(name: str, values: Any, n: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},); got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be finite")
    if np.any(v < 0.0):
        raise ValueError(f"{name} must be >= 0")
    return v


def _hy4_depth_prior(rel: float, in_band: bool) -> float:
    gauss = math.exp(-0.5 * ((rel - HY4_PEAK_RELATIVE_DEPTH) / _DEPTH_SIGMA) ** 2)
    boost = HY4_HYPER_CONNECTION_PLASTICITY_PRIOR if in_band else 1.0
    return float(gauss * boost / HY4_HYPER_CONNECTION_PLASTICITY_PRIOR)  # in [0, 1]


def compute_plasticity_profile(
    num_layers: int,
    fisher_by_layer: np.ndarray | Sequence[float] | None = None,
    hyper_connection_gains: np.ndarray | Sequence[float] | None = None,
    base_ewc_lambda: float = 1.0,
) -> PlasticityProfile:
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("num_layers must be an integer >= 1")
    if not math.isfinite(base_ewc_lambda) or base_ewc_lambda < 0.0:
        raise ValueError("base_ewc_lambda must be finite and >= 0")
    rel = np.arange(num_layers, dtype=np.float64) / num_layers
    if fisher_by_layer is None:
        raw_f = 0.1 + 0.9 * (1.0 - rel)  # foundational prior: early layers matter more
        source = "default_depth_prior"
    else:
        raw_f = _per_layer_vector("fisher_by_layer", fisher_by_layer, num_layers)
        source = "provided"
    # saturating, scale-aware importance in [0, 1): F / (F + mean F).  A uniform Fisher gives 0.5 everywhere,
    # a layer far above the mean approaches 1, and an all-zero Fisher gives 0.
    ref = float(raw_f.mean())
    fisher = raw_f / (raw_f + ref) if ref > 0.0 else np.zeros(num_layers)
    if hyper_connection_gains is None:
        gains = np.ones(num_layers)
    else:
        raw_g = _per_layer_vector("hyper_connection_gains", hyper_connection_gains, num_layers)
        gmax = float(raw_g.max())
        gains = raw_g / gmax if gmax > 0.0 else np.zeros(num_layers)
    band = select_upper_35_layer_band(num_layers)
    band_set = set(band)
    layers: list[LayerPlasticity] = []
    for i in range(num_layers):
        in_band = i in band_set
        prior = _hy4_depth_prior(float(rel[i]), in_band)
        score = float(min(1.0, max(0.0, prior * (1.0 - fisher[i]) * gains[i])))
        risk = float(min(1.0, max(0.0, 0.55 * fisher[i] + 0.45 * (1.0 - rel[i]))))
        rank = int(min(MAX_RANK, max(MIN_RANK, round(HY4_EFFECTIVE_RANK * (0.5 + 1.5 * score)))))
        layers.append(
            LayerPlasticity(
                layer_idx=i,
                relative_depth=float(rel[i]),
                in_upper_35_band=in_band,
                hy4_depth_prior=prior,
                fisher_importance=float(fisher[i]),
                ewc_stiffness=float(base_ewc_lambda * fisher[i]),
                plasticity_score=score,
                forgetting_risk=risk,
                recommended_rank=rank,
            )
        )
    peak = max(layers, key=lambda x: (x.plasticity_score, -x.layer_idx)).layer_idx
    return PlasticityProfile(
        num_layers=num_layers,
        layers=tuple(layers),
        upper_band=tuple(band),
        peak_layer=peak,
        base_ewc_lambda=float(base_ewc_lambda),
        fisher_source=source,
    )


# ---------------------------------------------------------------------------
# Minimal parameter edit planner
# ---------------------------------------------------------------------------
@dataclass
class MinimalEditPlan:
    selected_layers: tuple[int, ...]
    ranks: dict[int, int]
    total_params: int
    expected_adaptation_gain: float
    expected_forgetting_risk: float
    target_satisfied: bool
    within_budget: bool
    max_params: int
    max_forgetting_risk: float
    target_adaptation_score: float
    timestamp_et: str = field(default_factory=now_et_iso)


def layer_adaptation_gain(score: float, rank: int) -> float:
    """Diminishing-returns gain of a rank-``rank`` adapter on a layer of given score."""
    if rank <= 0:
        return 0.0
    return float(score * (1.0 - math.exp(-rank / HY4_EFFECTIVE_RANK)))


def plan_minimal_parameter_edit(
    profile: PlasticityProfile,
    hidden_dim: int,
    max_params: int,
    max_forgetting_risk: float = 0.45,
    target_adaptation_score: float = 0.6,
) -> MinimalEditPlan:
    """Greedy marginal-gain-per-parameter selection of (layer, rank) adapters.

    Adapter cost per layer is ``2 * hidden_dim * rank``.  Only layers with
    ``forgetting_risk <= max_forgetting_risk`` are eligible; ranks are capped at the
    layer's ``recommended_rank``.  Plan gain is the noisy-OR ``1 - Π(1 - g_l)``.
    Selection stops as soon as the target is met (minimality) or the budget is spent.
    """
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
        raise ValueError("hidden_dim must be an integer >= 1")
    if isinstance(max_params, bool) or not isinstance(max_params, int) or max_params < 0:
        raise ValueError("max_params must be an integer >= 0")
    if not (math.isfinite(max_forgetting_risk) and 0.0 <= max_forgetting_risk <= 1.0):
        raise ValueError("max_forgetting_risk must be in [0, 1]")
    if not (math.isfinite(target_adaptation_score) and 0.0 <= target_adaptation_score <= 1.0):
        raise ValueError("target_adaptation_score must be in [0, 1]")

    eligible = [l for l in profile.layers if l.forgetting_risk <= max_forgetting_risk and l.plasticity_score > 0.0]
    ranks: dict[int, int] = {}
    unit = 2 * hidden_dim
    params = 0
    fail = 1.0  # Π(1 - g)

    def gain_now() -> float:
        return 1.0 - fail

    while gain_now() < target_adaptation_score:
        if params + unit > max_params:
            break
        best: tuple[float, int] | None = None
        best_l: LayerPlasticity | None = None
        for l in eligible:
            r = ranks.get(l.layer_idx, 0)
            if r >= l.recommended_rank:
                continue
            g_old = layer_adaptation_gain(l.plasticity_score, r)
            g_new = layer_adaptation_gain(l.plasticity_score, r + 1)
            others = fail / (1.0 - g_old) if g_old < 1.0 else 0.0
            marginal = others * (g_new - g_old)  # gain on plan-level success prob
            key = (marginal / unit, -l.layer_idx)
            if best is None or key > best:
                best, best_l = key, l
        if best_l is None or best[0] <= 0.0:
            break
        r = ranks.get(best_l.layer_idx, 0)
        g_old = layer_adaptation_gain(best_l.plasticity_score, r)
        g_new = layer_adaptation_gain(best_l.plasticity_score, r + 1)
        fail = fail / (1.0 - g_old) * (1.0 - g_new) if g_old < 1.0 else 0.0
        ranks[best_l.layer_idx] = r + 1
        params += unit

    by_idx = {l.layer_idx: l for l in profile.layers}
    sel = tuple(sorted(ranks))
    if params:
        risk = sum(by_idx[i].forgetting_risk * ranks[i] for i in sel) / sum(ranks.values())
    else:
        risk = 0.0
    gain = float(min(1.0, max(0.0, gain_now())))
    return MinimalEditPlan(
        selected_layers=sel,
        ranks={i: ranks[i] for i in sel},
        total_params=params,
        expected_adaptation_gain=gain,
        expected_forgetting_risk=float(risk),
        target_satisfied=bool(gain >= target_adaptation_score),
        within_budget=params <= max_params,
        max_params=max_params,
        max_forgetting_risk=float(max_forgetting_risk),
        target_adaptation_score=float(target_adaptation_score),
    )


# ---------------------------------------------------------------------------
# Pareto frontier
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ParetoPoint:
    config_id: str
    adaptation_gain: float
    retention_score: float
    param_count: int = 0
    forgetting_risk: float = 0.0


@dataclass
class ParetoFrontierReport:
    frontier: tuple[ParetoPoint, ...]
    dominated: tuple[ParetoPoint, ...]
    hypervolume: float
    knee_point: ParetoPoint | None
    num_points: int
    timestamp_et: str = field(default_factory=now_et_iso)


def _validate_point(p: ParetoPoint) -> None:
    for name in ("adaptation_gain", "retention_score"):
        v = getattr(p, name)
        if not (isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0):
            raise ValueError(f"ParetoPoint {p.config_id!r}: {name} must be finite in [0, 1]; got {v!r}")
    if not math.isfinite(p.forgetting_risk) or p.param_count < 0:
        raise ValueError(f"ParetoPoint {p.config_id!r}: invalid param_count/forgetting_risk")


def pareto_frontier(points: Sequence[ParetoPoint]) -> tuple[list[ParetoPoint], list[ParetoPoint]]:
    """Exact non-dominated set maximising adaptation and retention. Returns (frontier, dominated)."""
    for p in points:
        _validate_point(p)
    ordered = sorted(points, key=lambda p: (-p.adaptation_gain, -p.retention_score, p.config_id))
    frontier: list[ParetoPoint] = []
    dominated: list[ParetoPoint] = []
    best_ret = -math.inf
    for p in ordered:
        if p.retention_score > best_ret:
            frontier.append(p)
            best_ret = p.retention_score
        else:  # another point has >= adaptation and >= retention (equal coords: first id wins)
            dominated.append(p)
    return frontier, dominated


def hypervolume_2d(frontier: Sequence[ParetoPoint]) -> float:
    """Area dominated by the frontier within [0,1]x[0,1] (reference point (0, 0))."""
    pts = sorted(frontier, key=lambda p: -p.adaptation_gain)
    area, prev_ret = 0.0, 0.0
    for p in pts:
        if p.retention_score > prev_ret:
            area += p.adaptation_gain * (p.retention_score - prev_ret)
            prev_ret = p.retention_score
    return float(area)


def _sweep_candidates(profile: PlasticityProfile, hidden_dim: int, lambdas: Sequence[float]) -> list[ParetoPoint]:
    n = profile.num_layers
    band = set(profile.upper_band)
    sets = {
        "upper35": [l for l in profile.layers if l.layer_idx in band],
        "lower": [l for l in profile.layers if l.layer_idx not in band],
        "all": list(profile.layers),
    }
    out: list[ParetoPoint] = []
    for lam in lambdas:
        if not math.isfinite(lam) or lam < 0.0:
            raise ValueError("lambdas must be finite and >= 0")
        for name, layers in sets.items():
            if not layers:
                continue
            for rank in (1, 2, 4, 8):
                fail, keep = 1.0, 1.0
                for l in layers:
                    stiff = 1.0 + lam * l.fisher_importance
                    g = layer_adaptation_gain(l.plasticity_score, rank) / stiff
                    fail *= 1.0 - g
                    keep *= 1.0 - 0.5 * min(1.0, l.forgetting_risk / stiff) * min(1.0, rank / MAX_RANK * 2 + 0.5)
                retention = float(min(1.0, max(0.0, keep)))
                out.append(
                    ParetoPoint(
                        config_id=f"{name}/r{rank}/lam{lam:g}",
                        adaptation_gain=float(min(1.0, max(0.0, 1.0 - fail))),
                        retention_score=retention,
                        param_count=2 * hidden_dim * rank * len(layers),
                        forgetting_risk=1.0 - retention,
                    )
                )
    return out


def compute_retention_adaptation_pareto(
    candidates: Sequence[ParetoPoint] | None = None,
    profile: PlasticityProfile | None = None,
    hidden_dim: int = 1024,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
) -> ParetoFrontierReport:
    """Pareto analysis of explicit candidates, or of a sweep derived from ``profile``."""
    if candidates is None and profile is None:
        raise ValueError("provide candidates or a profile")
    if hidden_dim < 1:
        raise ValueError("hidden_dim must be >= 1")
    pts = list(candidates) if candidates is not None else _sweep_candidates(profile, hidden_dim, lambdas)  # type: ignore[arg-type]
    if not pts:
        raise ValueError("no Pareto candidates")
    frontier, dominated = pareto_frontier(pts)
    knee = min(
        frontier,
        key=lambda p: (math.hypot(1.0 - p.adaptation_gain, 1.0 - p.retention_score), p.config_id),
    )
    return ParetoFrontierReport(
        frontier=tuple(frontier),
        dominated=tuple(dominated),
        hypervolume=hypervolume_2d(frontier),
        knee_point=knee,
        num_points=len(pts),
    )
