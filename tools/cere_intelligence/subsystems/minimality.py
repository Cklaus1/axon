"""CERE subsystem #23 ``cere/minimality`` -- minimal sufficient implementation.

Finds the smallest implementation of a capability (params, rank, heads, experts,
FLOPs, latency, prerequisite count) that still retains ``min_retention_ratio`` of
the baseline score.  Two modes:

* Mode A -- pick the best feasible candidate from a discrete set.
* Mode B -- coordinate descent over per-axis grids using O(log N) binary search
  per axis, followed by greedy prerequisite pruning.

Standalone (stdlib only).  ``spine`` is optional and imported lazily.
All timestamps are US Eastern; UTC is never emitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

try:  # optional composition with the shared spine (merged by a parallel PR)
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover
    _spine = None

_ET = ZoneInfo("America/New_York")
_TS_FMT = "%Y-%m-%d %H:%M:%S %Z"
SUBSYSTEM_ID = "cere/minimality"
_TOL = 1e-12

AXES: tuple[str, ...] = ("params", "rank", "heads", "experts", "flops", "latency_ms", "prerequisites")
_SEARCH_AXES: tuple[str, ...] = ("params", "rank", "heads", "experts", "flops", "latency_ms")
_INT_AXES = {"params", "rank", "heads", "experts"}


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


class NoFeasibleMinimalImplementationError(ValueError):
    pass


def _real(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) and not hasattr(v, "__float__"):
        raise ValueError(f"{name} must be a real number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f}")
    return f


def _int(name: str, v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int) and not (hasattr(v, "__index__")):
        raise ValueError(f"{name} must be an integer, got {v!r}")
    return int(v)


@dataclass(frozen=True)
class ImplementationCandidate:
    candidate_id: str
    score: float
    params: int
    rank: int
    heads: int
    experts: int
    flops: float
    latency_ms: float
    required_prerequisites: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise ValueError("candidate_id must be a non-empty string")
        object.__setattr__(self, "score", _real("score", self.score))
        for n in ("params", "rank", "heads", "experts"):
            object.__setattr__(self, n, _int(n, getattr(self, n)))
        if self.params <= 0:
            raise ValueError("params must be strictly positive")
        for n in ("rank", "heads", "experts"):
            if getattr(self, n) < 0:
                raise ValueError(f"{n} must be non-negative")
        for n in ("flops", "latency_ms"):
            v = _real(n, getattr(self, n))
            if v < 0:
                raise ValueError(f"{n} must be non-negative")
            object.__setattr__(self, n, v)
        prereqs = self.required_prerequisites
        if isinstance(prereqs, str):
            raise ValueError("required_prerequisites must be a sequence of ids, not a str")
        object.__setattr__(self, "required_prerequisites", tuple(prereqs))

    @property
    def prereq_count(self) -> int:
        return len(self.required_prerequisites)

    def axis_value(self, axis: str) -> float:
        if axis == "prerequisites":
            return float(self.prereq_count)
        if axis not in _SEARCH_AXES:
            raise ValueError(f"unknown axis '{axis}'; expected one of {AXES}")
        return float(getattr(self, axis))

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id, "score": self.score, "params": self.params,
            "rank": self.rank, "heads": self.heads, "experts": self.experts,
            "flops": self.flops, "latency_ms": self.latency_ms,
            "required_prerequisites": list(self.required_prerequisites),
            "prereq_count": self.prereq_count,
        }


# --------------------------------------------------------------------------- #
# binary search along one axis
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AxisSearchResult:
    axis_name: str
    feasible: bool
    minimal_value: Optional[float]
    retained_score: Optional[float]  # evaluate_fn(minimal_value) / baseline_score
    evaluations: int
    trace: tuple[Mapping[str, Any], ...]
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {"axis_name": self.axis_name, "feasible": self.feasible,
                "minimal_value": self.minimal_value, "retained_score": self.retained_score,
                "evaluations": self.evaluations, "trace": [dict(t) for t in self.trace],
                "timestamp_et": self.timestamp_et}


def _check_ratio(r: Any) -> float:
    r = _real("min_retention_ratio", r)
    if not 0.0 < r <= 1.0:
        raise ValueError("min_retention_ratio must be in (0, 1]")
    return r


def _check_baseline_score(s: Any) -> float:
    s = _real("baseline_score", s)
    if s <= 0.0:
        raise ValueError("baseline_score must be > 0 (retention is undefined otherwise)")
    return s


def binary_search_minimal_axis(
    axis_name: str,
    sorted_values: Sequence[float],
    evaluate_fn: Callable[[float], float],
    baseline_score: float,
    min_retention_ratio: float = 0.95,
) -> AxisSearchResult:
    """Smallest value v in ``sorted_values`` (ascending) with
    ``evaluate_fn(v) / baseline_score >= min_retention_ratio``.

    Assumes retention is monotone non-decreasing in the value.  Uses one
    evaluation of the largest value plus at most ceil(log2 N) probes; every value
    is evaluated at most once.
    """
    ratio = _check_ratio(min_retention_ratio)
    base = _check_baseline_score(baseline_score)
    vals = [_real(f"sorted_values[{i}]", v) for i, v in enumerate(sorted_values)]
    if not vals:
        raise ValueError("sorted_values must be non-empty")
    if any(b < a for a, b in zip(vals, vals[1:])):
        raise ValueError("sorted_values must be ascending")

    trace: list[dict[str, Any]] = []
    cache: dict[int, float] = {}

    def probe(i: int) -> float:
        if i not in cache:
            s = _real(f"evaluate_fn({vals[i]})", evaluate_fn(vals[i]))
            cache[i] = s
            trace.append({"axis": axis_name, "index": i, "value": vals[i], "score": s,
                          "retained": s / base, "passes": s / base >= ratio - _TOL})
        return cache[i]

    def ok(i: int) -> bool:
        return probe(i) / base >= ratio - _TOL

    hi = len(vals) - 1
    if not ok(hi):
        return AxisSearchResult(axis_name, False, None, None, len(cache), tuple(trace), _now_et())
    lo = 0
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return AxisSearchResult(axis_name, True, vals[lo], probe(lo) / base, len(cache),
                            tuple(trace), _now_et())


# --------------------------------------------------------------------------- #
# result
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MinimalityResult:
    baseline: ImplementationCandidate
    minimal: Optional[ImplementationCandidate]
    feasible: bool
    min_retention_ratio: float
    mode: str
    primary_axis: str
    retained_score: Optional[float]
    compression_ratio: Optional[float]
    param_reduction_pct: Optional[float]
    relative_score_per_param: Optional[float]
    axis_reduction_pct: Mapping[str, float]
    axis_compression_ratio: Mapping[str, Optional[float]]
    evaluations: int
    search_trace: tuple[Mapping[str, Any], ...]
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": SUBSYSTEM_ID,
            "baseline": self.baseline.to_dict(),
            "minimal": None if self.minimal is None else self.minimal.to_dict(),
            "feasible": self.feasible,
            "min_retention_ratio": self.min_retention_ratio,
            "mode": self.mode,
            "primary_axis": self.primary_axis,
            "retained_score": self.retained_score,
            "compression_ratio": self.compression_ratio,
            "param_reduction_pct": self.param_reduction_pct,
            "relative_score_per_param": self.relative_score_per_param,
            "axis_reduction_pct": dict(self.axis_reduction_pct),
            "axis_compression_ratio": dict(self.axis_compression_ratio),
            "evaluations": self.evaluations,
            "search_trace": [dict(t) for t in self.search_trace],
            "timestamp_et": self.timestamp_et,
        }


MinimalityMetrics = MinimalityResult  # spec alias


def _build_result(
    baseline: ImplementationCandidate,
    minimal: Optional[ImplementationCandidate],
    ratio: float,
    mode: str,
    primary_axis: str,
    evaluations: int,
    trace: Sequence[Mapping[str, Any]],
) -> MinimalityResult:
    if minimal is None:
        res = MinimalityResult(baseline, None, False, ratio, mode, primary_axis, None, None,
                               None, None, {}, {}, evaluations, tuple(trace), _now_et())
    else:
        pct: dict[str, float] = {}
        comp: dict[str, Optional[float]] = {}
        for ax in AXES:
            b, m = baseline.axis_value(ax), minimal.axis_value(ax)
            pct[ax] = 0.0 if b == 0 else (1.0 - m / b) * 100.0
            comp[ax] = (1.0 if b == 0 else None) if m == 0 else b / m
        res = MinimalityResult(
            baseline=baseline, minimal=minimal, feasible=True, min_retention_ratio=ratio,
            mode=mode, primary_axis=primary_axis,
            retained_score=minimal.score / baseline.score,
            compression_ratio=baseline.params / minimal.params,
            param_reduction_pct=(1.0 - minimal.params / baseline.params) * 100.0,
            relative_score_per_param=(minimal.score / minimal.params)
            / (baseline.score / baseline.params),
            axis_reduction_pct=pct, axis_compression_ratio=comp,
            evaluations=evaluations, search_trace=tuple(trace), timestamp_et=_now_et(),
        )
    _emit("cere/minimality.result", res.to_dict())
    return res


# --------------------------------------------------------------------------- #
# Mode B plumbing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AxisEvaluator:
    """Grid + evaluator for one axis.  ``evaluate(value, config) -> score`` where
    ``config`` is the current full configuration (dict over the 6 numeric axes plus
    ``prerequisites``: tuple).  For the ``prerequisites`` axis ``values`` is ignored
    and ``evaluate(prereq_tuple, config)`` is called on candidate subsets."""

    values: Sequence[float]
    evaluate: Callable[[Any, Mapping[str, Any]], float]


def _tie_key(c: ImplementationCandidate) -> tuple:
    return (c.params, c.flops, c.latency_ms, c.rank, c.heads, c.experts,
            len(c.required_prerequisites), c.candidate_id)


def _config_of(c: ImplementationCandidate) -> dict[str, Any]:
    return {"params": c.params, "rank": c.rank, "heads": c.heads, "experts": c.experts,
            "flops": c.flops, "latency_ms": c.latency_ms,
            "prerequisites": tuple(c.required_prerequisites)}


def _cast(axis: str, v: float) -> Any:
    return int(round(v)) if axis in _INT_AXES else float(v)


def find_minimal_implementation(
    baseline: ImplementationCandidate,
    candidates: Optional[Sequence[ImplementationCandidate]] = None,
    axis_evaluators: Optional[Mapping[str, AxisEvaluator]] = None,
    min_retention_ratio: float = 0.95,
    axis_weights: Optional[Mapping[str, float]] = None,
    primary_axis: str = "params",
    fail_on_infeasible: bool = False,
    candidate_evaluator: Optional[Callable[[Mapping[str, Any]], float]] = None,
    axis_grids: Optional[Mapping[str, Sequence[float]]] = None,
    max_rounds: int = 8,
) -> MinimalityResult:
    """Find the minimal implementation retaining ``min_retention_ratio`` of baseline.

    Mode A: ``candidates`` -- filter by retention, then minimise ``primary_axis``
    (or the weighted normalised cost over all 7 axes if ``axis_weights``), with a
    deterministic multi-axis tie-break.
    Mode B: ``axis_evaluators`` (per-axis ``AxisEvaluator``) or ``candidate_evaluator``
    + ``axis_grids`` -- coordinate descent with binary search per axis, then greedy
    prerequisite pruning.  Fail-closed when nothing retains the floor.
    """
    if not isinstance(baseline, ImplementationCandidate):
        raise ValueError("baseline must be an ImplementationCandidate")
    ratio = _check_ratio(min_retention_ratio)
    _check_baseline_score(baseline.score)
    if primary_axis not in AXES:
        raise ValueError(f"primary_axis must be one of {AXES}")
    weights: Optional[dict[str, float]] = None
    if axis_weights is not None:
        unknown = set(axis_weights) - set(AXES)
        if unknown:
            raise ValueError(f"unknown axis_weights keys: {sorted(unknown)}")
        weights = {a: _real(f"axis_weights[{a}]", axis_weights.get(a, 0.0)) for a in AXES}
        if any(v < 0 for v in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError("axis_weights must be non-negative with a positive sum")

    mode_b_inputs = axis_evaluators is not None or candidate_evaluator is not None
    if candidates is not None and mode_b_inputs:
        raise ValueError("give either candidates (Mode A) or evaluators (Mode B), not both")
    if candidates is None and not mode_b_inputs:
        raise ValueError("need candidates (Mode A) or axis_evaluators/candidate_evaluator (Mode B)")

    # ----------------------------- Mode A --------------------------------- #
    if candidates is not None:
        cands = list(candidates)
        if len({c.candidate_id for c in cands}) != len(cands):
            raise ValueError("candidate ids must be unique")
        trace: list[dict[str, Any]] = []
        feasible: list[ImplementationCandidate] = []
        for c in cands:
            r = c.score / baseline.score
            passes = r >= ratio - _TOL
            trace.append({"candidate_id": c.candidate_id, "retained": r, "passes": passes})
            if passes:
                feasible.append(c)
        if not feasible:
            if fail_on_infeasible:
                raise NoFeasibleMinimalImplementationError(
                    f"no candidate retains >= {ratio:g} of baseline score {baseline.score:g}")
            return _build_result(baseline, None, ratio, "discrete", primary_axis, 0, trace)

        def norm_cost(c: ImplementationCandidate) -> float:
            tot = 0.0
            for ax in AXES:
                b = baseline.axis_value(ax)
                tot += weights[ax] * (c.axis_value(ax) / (b if b > 0 else 1.0))  # type: ignore[index]
            return tot

        if weights is not None:
            best = min(feasible, key=lambda c: (norm_cost(c),) + _tie_key(c))
        else:
            best = min(feasible, key=lambda c: (c.axis_value(primary_axis),) + _tie_key(c))
        return _build_result(baseline, best, ratio, "discrete", primary_axis, 0, trace)

    # ----------------------------- Mode B --------------------------------- #
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError("max_rounds must be a positive int")
    specs: dict[str, AxisEvaluator] = dict(axis_evaluators or {})
    if candidate_evaluator is not None:
        if not axis_grids:
            raise ValueError("candidate_evaluator requires axis_grids")
        for ax, grid in (axis_grids or {}).items():
            if ax in specs:
                raise ValueError(f"axis '{ax}' given in both axis_evaluators and axis_grids")
            if ax == "prerequisites":
                continue
            specs[ax] = AxisEvaluator(
                grid, lambda v, cfg, _ax=ax: candidate_evaluator({**cfg, _ax: _cast(_ax, v)}))
        if "prerequisites" not in specs:
            specs["prerequisites"] = AxisEvaluator(
                (), lambda subset, cfg: candidate_evaluator({**cfg, "prerequisites": tuple(subset)}))
    bad = set(specs) - set(_SEARCH_AXES) - {"prerequisites"}
    if bad:
        raise ValueError(f"unknown axes in evaluators: {sorted(bad)}")
    if not specs:
        raise ValueError("no axes to search")

    cfg = _config_of(baseline)
    score = baseline.score
    trace_b: list[dict[str, Any]] = []
    evals = 0

    def run_descent() -> bool:
        """One coordinate sweep; returns True if any axis shrank."""
        nonlocal cfg, score, evals
        changed = False
        for ax in _SEARCH_AXES:
            if ax not in specs:
                continue
            cur = float(cfg[ax])
            grid = sorted({_real(f"{ax} grid value", v) for v in specs[ax].values} | {cur})
            grid = [v for v in grid if v <= cur]
            if ax == "params" and grid and grid[0] <= 0:
                raise ValueError("params grid values must be strictly positive")
            if grid and grid[0] < 0:
                raise ValueError(f"{ax} grid values must be non-negative")
            snap = dict(cfg)
            res = binary_search_minimal_axis(
                ax, grid, lambda v, _ax=ax, _snap=snap: specs[_ax].evaluate(_cast(_ax, v), dict(_snap)),
                baseline.score, ratio)
            evals += res.evaluations
            trace_b.extend(res.trace)
            if not res.feasible:
                return_infeasible()
            if res.minimal_value is not None and res.minimal_value < cur:
                cfg[ax] = _cast(ax, res.minimal_value)
                changed = True
            score = res.retained_score * baseline.score  # type: ignore[operator]
        return changed

    class _Infeasible(Exception):
        pass

    def return_infeasible() -> None:
        raise _Infeasible()

    def prune() -> bool:
        nonlocal cfg, score, evals
        if "prerequisites" not in specs:
            return False
        changed = False
        for pr in sorted(cfg["prerequisites"]):
            trial = tuple(p for p in cfg["prerequisites"] if p != pr)
            s = _real("prerequisite evaluation", specs["prerequisites"].evaluate(trial, dict(cfg)))
            evals += 1
            ok = s / baseline.score >= ratio - _TOL
            trace_b.append({"axis": "prerequisites", "dropped": pr, "score": s,
                            "retained": s / baseline.score, "passes": ok})
            if ok:
                cfg["prerequisites"] = trial
                score = s
                changed = True
        return changed

    try:
        for _ in range(max_rounds):
            a = run_descent()
            b = prune()
            if not (a or b):
                break
    except _Infeasible:
        if fail_on_infeasible:
            raise NoFeasibleMinimalImplementationError(
                f"baseline configuration does not retain >= {ratio:g} under the supplied evaluators"
            ) from None
        return _build_result(baseline, None, ratio, "search", primary_axis, evals, trace_b)

    minimal = ImplementationCandidate(
        candidate_id=f"{baseline.candidate_id}::minimal",
        score=score, params=cfg["params"], rank=cfg["rank"], heads=cfg["heads"],
        experts=cfg["experts"], flops=cfg["flops"], latency_ms=cfg["latency_ms"],
        required_prerequisites=tuple(cfg["prerequisites"]),
    )
    return _build_result(baseline, minimal, ratio, "search", primary_axis, evals, trace_b)


__all__ = [
    "AXES",
    "AxisEvaluator",
    "AxisSearchResult",
    "ImplementationCandidate",
    "MinimalityMetrics",
    "MinimalityResult",
    "NoFeasibleMinimalImplementationError",
    "binary_search_minimal_axis",
    "find_minimal_implementation",
]
