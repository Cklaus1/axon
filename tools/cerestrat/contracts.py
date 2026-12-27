"""CereStrat §3–§4: Unified Environment Contract, Typed Objective & Lexicographic Constraint Gate."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

VALID_DIRECTIONS = ("maximize", "minimize")
VALID_OPS = ("eq", "ne", "lt", "le", "gt", "ge")


@dataclass(frozen=True)
class Step:
    observation: Any
    rewards: dict[str, float]
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Environment(Protocol):
    """Canonical CereStrat §3 multi-agent decision-process contract (strict superset of NC §9)."""

    def reset(self, seed: int = 0, scenario: dict[str, Any] | None = None) -> Any: ...
    def observe(self, agent_id: str) -> Any: ...
    def legal_actions(self, agent_id: str) -> list[Any]: ...
    def step(self, actions: dict[str, Any]) -> Step: ...
    def snapshot(self) -> bytes: ...
    def restore(self, snapshot: bytes) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class MetricSpec:
    metric: str
    direction: str  # "maximize" | "minimize"
    unit: str = "scalar"


@dataclass(frozen=True)
class HardConstraint:
    metric: str
    op: str  # "eq" | "ne" | "lt" | "le" | "gt" | "ge"
    value: float


@dataclass(frozen=True)
class ObjectiveSpec:
    id: str
    environment: str
    primary: MetricSpec
    secondary: tuple[MetricSpec, ...] = ()
    constraints: tuple[HardConstraint, ...] = ()
    max_steps: int = 100
    wall_seconds: float = 30.0


def _check_op(lhs: float, op: str, rhs: float) -> bool:
    if op == "eq":
        return abs(lhs - rhs) <= 1e-9
    if op == "ne":
        return abs(lhs - rhs) > 1e-9
    if op == "lt":
        return lhs < rhs
    if op == "le":
        return lhs <= rhs
    if op == "gt":
        return lhs > rhs
    if op == "ge":
        return lhs >= rhs
    raise ValueError(f"unsupported constraint op: {op!r}")


def validate_objective(spec: ObjectiveSpec, known_metrics: set[str]) -> tuple[bool, list[str]]:
    """Fail-closed validation of typed objectives, metrics, directions, and constraint feasibility."""
    errors: list[str] = []
    if not spec.id or not spec.id.strip():
        errors.append("empty_objective_id")
    if not spec.environment or not spec.environment.strip():
        errors.append("empty_environment_id")
    if spec.max_steps <= 0 or spec.wall_seconds <= 0:
        errors.append("non_positive_budget")
    if spec.primary.metric not in known_metrics:
        errors.append(f"unknown_primary_metric:{spec.primary.metric}")
    if spec.primary.direction not in VALID_DIRECTIONS:
        errors.append(f"invalid_primary_direction:{spec.primary.direction}")
    for sec in spec.secondary:
        if sec.metric not in known_metrics:
            errors.append(f"unknown_secondary_metric:{sec.metric}")
        if sec.direction not in VALID_DIRECTIONS:
            errors.append(f"invalid_secondary_direction:{sec.direction}")

    # Track per-metric feasibility interval [lo, hi] to catch unsatisfiable contradictions.
    bounds: dict[str, list[float]] = {}
    strict_lo: dict[str, bool] = {}
    strict_hi: dict[str, bool] = {}
    neq_vals: dict[str, set[float]] = {}

    for c in spec.constraints:
        if c.metric not in known_metrics:
            errors.append(f"unknown_constraint_metric:{c.metric}")
            continue
        if c.op not in VALID_OPS:
            errors.append(f"invalid_constraint_op:{c.op}")
            continue
        lo, hi = bounds.get(c.metric, [float("-inf"), float("inf")])
        s_lo = strict_lo.get(c.metric, False)
        s_hi = strict_hi.get(c.metric, False)
        if c.op == "ge":
            if c.value > lo:
                lo, s_lo = c.value, False
        elif c.op == "gt":
            if c.value > lo or (c.value == lo and not s_lo):
                lo, s_lo = c.value, True
        elif c.op == "le":
            if c.value < hi:
                hi, s_hi = c.value, False
        elif c.op == "lt":
            if c.value < hi or (c.value == hi and not s_hi):
                hi, s_hi = c.value, True
        elif c.op == "eq":
            if c.value > lo:
                lo, s_lo = c.value, False
            if c.value < hi:
                hi, s_hi = c.value, False
        elif c.op == "ne":
            neq_vals.setdefault(c.metric, set()).add(float(c.value))
        bounds[c.metric] = [lo, hi]
        strict_lo[c.metric] = s_lo
        strict_hi[c.metric] = s_hi

    for metric, (lo, hi) in bounds.items():
        if lo > hi or (lo == hi and (strict_lo.get(metric, False) or strict_hi.get(metric, False))):
            errors.append(f"unsatisfiable_constraints:{metric}")
        elif lo == hi and lo in neq_vals.get(metric, set()):
            errors.append(f"unsatisfiable_eq_ne_constraints:{metric}")

    return (len(errors) == 0), errors


def evaluate_lexicographic(
    metrics: dict[str, float], spec: ObjectiveSpec
) -> tuple[bool, tuple[int, float]]:
    """Evaluate hard constraints outside reward optimization.

    Returns `(compliant, rank_key)` where a larger `rank_key` is strictly better:
    any compliant candidate (`rank_key[0] == 1`) ALWAYS beats any violating candidate (`0`).
    """
    for c in spec.constraints:
        if c.metric not in metrics:
            return False, (0, float("-inf"))
        if not _check_op(float(metrics[c.metric]), c.op, float(c.value)):
            return False, (0, float("-inf"))
    val = float(metrics.get(spec.primary.metric, 0.0))
    directed = val if spec.primary.direction == "maximize" else -val
    return True, (1, directed)
