"""CERE subsystem #22 ``cere/dependencies`` -- capability dependency graph.

Typed directed dependency graph (``capability DEPENDS ON prerequisite``) with
atomic cycle rejection, deterministic topological ordering, transitive install
planning that fails closed on missing prerequisites, a non-crashing audit, and a
causal-ablation check that a declared prerequisite actually matters.

Standalone (stdlib only).  ``spine`` is optional and imported lazily.
All timestamps are US Eastern; UTC is never emitted.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

try:  # optional composition with the shared spine (merged by a parallel PR)
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover
    _spine = None

_ET = ZoneInfo("America/New_York")
_TS_FMT = "%Y-%m-%d %H:%M:%S %Z"
SUBSYSTEM_ID = "cere/dependencies"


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


class DependencyCycleError(ValueError):
    def __init__(self, cycle: Sequence[str], message: Optional[str] = None) -> None:
        self.cycle: list[str] = list(cycle)
        super().__init__(message or "dependency cycle: " + " -> ".join(self.cycle))


class MissingPrerequisiteError(KeyError):
    def __init__(self, missing: Iterable[str], message: Optional[str] = None) -> None:
        self.missing: list[str] = sorted(set(missing))
        self._msg = message or f"missing prerequisites: {self.missing}"
        super().__init__(self._msg)

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return self._msg


class DependencyType(str, Enum):
    HARD_PREREQUISITE = "HARD_PREREQUISITE"
    DATA_SCHEMA = "DATA_SCHEMA"
    ROUTING = "ROUTING"
    RUNTIME = "RUNTIME"
    SOFT_ENHANCEMENT = "SOFT_ENHANCEMENT"


@dataclass(frozen=True)
class CapabilityNode:
    capability_id: str
    version: str = "1.0.0"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InstallPlan:
    targets: tuple[str, ...]
    order: tuple[str, ...]
    already_installed: tuple[str, ...]
    include_soft: bool
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {"subsystem": SUBSYSTEM_ID, "targets": list(self.targets),
                "order": list(self.order), "already_installed": list(self.already_installed),
                "include_soft": self.include_soft, "timestamp_et": self.timestamp_et}


@dataclass(frozen=True)
class MissingPrerequisiteAudit:
    missing: tuple[tuple[str, str, DependencyType], ...]
    is_clean: bool
    checked: tuple[str, ...]
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {"subsystem": SUBSYSTEM_ID,
                "missing": [[c, p, t.value] for c, p, t in self.missing],
                "is_clean": self.is_clean, "checked": list(self.checked),
                "timestamp_et": self.timestamp_et}


class CapabilityDependencyGraph:
    def __init__(self) -> None:
        self._nodes: dict[str, CapabilityNode] = {}
        # capability -> {prerequisite -> type}
        self._deps: dict[str, dict[str, DependencyType]] = {}

    # -- construction ------------------------------------------------------ #
    def add_capability(
        self, capability_id: str, version: str = "1.0.0", metadata: Optional[Mapping[str, Any]] = None
    ) -> CapabilityNode:
        if not isinstance(capability_id, str) or not capability_id:
            raise ValueError("capability_id must be a non-empty string")
        node = CapabilityNode(capability_id, str(version), dict(metadata or {}))
        self._nodes[capability_id] = node
        self._deps.setdefault(capability_id, {})
        return node

    @property
    def capabilities(self) -> tuple[str, ...]:
        return tuple(sorted(self._nodes))

    def has_capability(self, capability_id: str) -> bool:
        return capability_id in self._nodes

    def dependencies_of(self, capability_id: str) -> dict[str, DependencyType]:
        return dict(self._deps.get(capability_id, {}))

    def _path(self, start: str, goal: str) -> Optional[list[str]]:
        """Path start -> ... -> goal following 'depends on' edges (DFS)."""
        stack = [(start, [start])]
        seen = {start}
        while stack:
            cur, path = stack.pop()
            if cur == goal:
                return path
            for nxt in sorted(self._deps.get(cur, {}), reverse=True):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append((nxt, path + [nxt]))
        return None

    def add_dependency(
        self,
        capability_id: str,
        prerequisite_id: str,
        dep_type: DependencyType = DependencyType.HARD_PREREQUISITE,
        allow_unregistered_prereq: bool = False,
    ) -> None:
        """Declare ``capability_id`` DEPENDS ON ``prerequisite_id``.

        Atomic: a rejected edge leaves the graph exactly as it was.
        """
        dep_type = DependencyType(dep_type)
        if capability_id not in self._nodes:
            raise MissingPrerequisiteError([capability_id],
                                           f"capability '{capability_id}' is not registered")
        if not isinstance(prerequisite_id, str) or not prerequisite_id:
            raise ValueError("prerequisite_id must be a non-empty string")
        if capability_id == prerequisite_id:
            raise DependencyCycleError([capability_id, capability_id],
                                       f"self-dependency on '{capability_id}'")
        if prerequisite_id not in self._nodes and not allow_unregistered_prereq:
            raise MissingPrerequisiteError(
                [prerequisite_id], f"prerequisite '{prerequisite_id}' is not registered")
        # A new edge cap -> prereq closes a cycle iff prereq already reaches cap.
        back = self._path(prerequisite_id, capability_id)
        if back is not None:
            raise DependencyCycleError([capability_id] + back)
        self._deps[capability_id][prerequisite_id] = dep_type

    # -- ordering ---------------------------------------------------------- #
    def _edges(self, include_soft: bool) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for cap, d in self._deps.items():
            out[cap] = {p for p, t in d.items()
                        if (include_soft or t is not DependencyType.SOFT_ENHANCEMENT)}
        return out

    def _find_cycle(self, edges: Mapping[str, set[str]]) -> list[str]:
        color: dict[str, int] = {}
        for root in sorted(edges):
            if color.get(root):
                continue
            stack = [(root, iter(sorted(edges.get(root, ()))))]
            trail = [root]
            color[root] = 1
            while stack:
                node, it = stack[-1]
                for nxt in it:
                    if color.get(nxt) == 1:
                        return trail[trail.index(nxt):] + [nxt]
                    if not color.get(nxt):
                        color[nxt] = 1
                        trail.append(nxt)
                        stack.append((nxt, iter(sorted(edges.get(nxt, ())))))
                        break
                else:
                    color[node] = 2
                    trail.pop()
                    stack.pop()
        return []

    def _kahn(self, nodes: set[str], edges: Mapping[str, set[str]]) -> list[str]:
        indeg = {n: len([p for p in edges.get(n, ()) if p in nodes]) for n in nodes}
        dependents: dict[str, list[str]] = {n: [] for n in nodes}
        for n in nodes:
            for p in edges.get(n, ()):
                if p in nodes:
                    dependents[p].append(n)
        heap = [n for n, d in indeg.items() if d == 0]
        heapq.heapify(heap)
        order: list[str] = []
        while heap:
            n = heapq.heappop(heap)
            order.append(n)
            for m in dependents[n]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    heapq.heappush(heap, m)
        if len(order) != len(nodes):
            cyc = self._find_cycle({n: {p for p in edges.get(n, ()) if p in nodes} for n in nodes})
            raise DependencyCycleError(cyc)
        return order

    def topological_sort(self, include_soft: bool = True) -> list[str]:
        """Prerequisites strictly before dependents; lexicographic tie-break."""
        nodes = set(self._nodes)
        for d in self._deps.values():
            nodes |= set(d)  # unregistered-but-declared prerequisites
        return self._kahn(nodes, self._edges(include_soft))

    # -- planning ---------------------------------------------------------- #
    def resolve_install_plan(
        self,
        targets: Sequence[str],
        installed: Optional[Iterable[str]] = None,
        include_soft: bool = False,
    ) -> InstallPlan:
        tg = [targets] if isinstance(targets, str) else list(targets)
        if not tg:
            raise ValueError("targets must be non-empty")
        done = set(installed or ())
        missing = [t for t in tg if t not in self._nodes]
        edges = self._edges(include_soft)
        closure: set[str] = set()
        stack = list(tg)
        while stack:
            cur = stack.pop()
            if cur in closure:
                continue
            if cur not in self._nodes:
                missing.append(cur)
                continue
            closure.add(cur)
            stack.extend(edges.get(cur, ()))
        if missing:
            raise MissingPrerequisiteError(missing)
        order = [c for c in self._kahn(closure, edges) if c not in done]
        plan = InstallPlan(tuple(tg), tuple(order),
                           tuple(sorted(closure & done)), include_soft, _now_et())
        _emit("cere/dependencies.plan", plan.to_dict())
        return plan

    def audit_missing_prerequisites(
        self, targets: Optional[Sequence[str]] = None
    ) -> MissingPrerequisiteAudit:
        """Non-crashing: list every declared prerequisite that is not registered."""
        if isinstance(targets, str):
            targets = [targets]
        if targets is None:
            scope = sorted(self._deps)
        else:
            targets = list(targets)
            requested = set(targets)
            scope, seen, stack = [], set(), list(targets)
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                scope.append(cur)
                stack.extend(self._deps.get(cur, {}))
            scope.sort()
        rows: list[tuple[str, str, DependencyType]] = []
        for c in scope:
            if c not in self._nodes:
                # An unregistered *requested* target is itself missing; an unregistered
                # transitive prerequisite is already reported by the node that needs it.
                if targets is not None and c in requested:
                    rows.append((c, c, DependencyType.HARD_PREREQUISITE))
                continue
            for p, t in sorted(self._deps.get(c, {}).items()):
                if p not in self._nodes:
                    rows.append((c, p, t))
        audit = MissingPrerequisiteAudit(tuple(rows), not rows, tuple(scope), _now_et())
        _emit("cere/dependencies.audit", audit.to_dict())
        return audit


# --------------------------------------------------------------------------- #
# causal ablation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CausalAblationResult:
    capability_id: str
    prerequisite_id: str
    baseline_score: float
    ablated_score: float
    performance_drop: float
    relative_drop: float
    min_drop_threshold: float
    is_causal_prerequisite: bool
    method: str
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {"subsystem": SUBSYSTEM_ID, **{k: (v.value if isinstance(v, Enum) else v)
                                              for k, v in self.__dict__.items()}}


def _finite_score(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) and not hasattr(v, "__float__"):
        raise ValueError(f"{name} must be a real number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f}")
    return f


def verify_causal_prerequisite(
    capability_id: str,
    prerequisite_id: str,
    baseline_score: Optional[float] = None,
    ablated_score: Optional[float] = None,
    evaluator: Optional[Callable[[frozenset], float]] = None,
    full_stack: Optional[Iterable[str]] = None,
    min_drop_threshold: float = 0.05,
) -> CausalAblationResult:
    """Is ``prerequisite_id`` causally needed by ``capability_id``?

    Either pass explicit ``baseline_score``/``ablated_score`` or an ``evaluator``
    plus ``full_stack``; the evaluator is run on the full stack and on the stack
    with the prerequisite removed.
    """
    thr = _finite_score("min_drop_threshold", min_drop_threshold)
    if thr <= 0:
        raise ValueError("min_drop_threshold must be > 0")
    explicit = baseline_score is not None or ablated_score is not None
    if explicit and evaluator is not None:
        raise ValueError("give explicit scores OR an evaluator, not both")
    if evaluator is not None:
        if full_stack is None:
            raise ValueError("evaluator requires full_stack")
        stack = frozenset(full_stack)
        if prerequisite_id not in stack:
            raise ValueError(f"prerequisite '{prerequisite_id}' is not in full_stack")
        base = _finite_score("baseline_score", evaluator(stack))
        abl = _finite_score("ablated_score", evaluator(stack - {prerequisite_id}))
        method = "evaluator_ablation"
    else:
        if baseline_score is None or ablated_score is None:
            raise ValueError("need both baseline_score and ablated_score (or evaluator+full_stack)")
        base = _finite_score("baseline_score", baseline_score)
        abl = _finite_score("ablated_score", ablated_score)
        method = "explicit_scores"
    drop = base - abl
    rel = drop / abs(base) if base != 0.0 else (0.0 if drop == 0.0 else math.copysign(math.inf, drop))
    if not math.isfinite(rel):
        rel = 0.0 if drop == 0.0 else (1.0 if drop > 0 else -1.0)
    res = CausalAblationResult(
        capability_id=capability_id, prerequisite_id=prerequisite_id,
        baseline_score=base, ablated_score=abl, performance_drop=drop, relative_drop=rel,
        min_drop_threshold=thr, is_causal_prerequisite=drop >= thr, method=method,
        timestamp_et=_now_et(),
    )
    _emit("cere/dependencies.causal", res.to_dict())
    return res


__all__ = [
    "CapabilityDependencyGraph",
    "CapabilityNode",
    "CausalAblationResult",
    "DependencyCycleError",
    "DependencyType",
    "InstallPlan",
    "MissingPrerequisiteAudit",
    "MissingPrerequisiteError",
    "verify_causal_prerequisite",
]
