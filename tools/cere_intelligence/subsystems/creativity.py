"""``cere/creativity`` - verified discovery scoring and compositional invention.

Novelty alone is never rewarded: every candidate passes a HARD independent
verifier gate first. A candidate that fails the verifier (or reports a
non-positive correctness score) is scored 0 on every reward axis and can never
reach the Pareto frontier or the archive.

``spine`` is imported lazily so the module works standalone. All timestamps are
Eastern Time (``America/New_York``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy / optional: composes once the spine module lands
    from . import spine as _spine
except ImportError:  # pragma: no cover - exercised via standalone import
    _spine = None

SUBSYSTEM_NAME = "cere/creativity"
SCHEMA_VERSION = 1
ET_ZONE = ZoneInfo("America/New_York")
REJECT_UNVERIFIED = "failed_independent_verifier"
PARETO_AXES = ("novelty", "utility", "generalization", "diversity")
# composite weights over the five axes; correctness acts as a multiplicative gate
_WEIGHTS = {"novelty": 0.25, "utility": 0.30, "generalization": 0.25, "diversity": 0.20}


def et_now_iso() -> str:
    """Current Eastern Time as ISO-8601 with its numeric offset."""
    return datetime.now(ET_ZONE).replace(microsecond=0).isoformat()


def spine_available() -> bool:
    return _spine is not None


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _canon(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted((_canon(x) for x in v), key=repr)
    if isinstance(v, float) and round(v, 12) == v:
        return v
    return v


@dataclass
class CreativeCandidate:
    candidate_id: str
    strategy_type: str
    components: tuple[str, ...]
    parameters: dict[str, Any]
    relaxed_constraints: tuple[str, ...]
    embedding: list[float] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        self.components = tuple(self.components)
        self.relaxed_constraints = tuple(self.relaxed_constraints)
        if self.embedding is not None:
            e = np.asarray(self.embedding, dtype=np.float64)
            if e.ndim != 1 or e.size == 0 or not np.all(np.isfinite(e)):
                raise ValueError("embedding must be a non-empty finite 1-D vector")
            self.embedding = [float(x) for x in e]

    def canonical_signature(self) -> str:
        """Identity of the *structure* (not the id, description or embedding)."""
        body = {
            "type": self.strategy_type,
            "components": list(self.components),
            "relaxed": sorted(self.relaxed_constraints),
            "params": _canon(self.parameters),
        }
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=repr).encode("utf-8")).hexdigest()


@dataclass
class CreativityMetrics:
    candidate_id: str
    novelty: float
    correctness: float
    utility: float
    generalization: float
    diversity: float
    verified: bool
    composite_score: float
    rejection_reason: str | None
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "novelty": float(self.novelty),
            "correctness": float(self.correctness),
            "utility": float(self.utility),
            "generalization": float(self.generalization),
            "diversity": float(self.diversity),
            "verified": bool(self.verified),
            "composite_score": float(self.composite_score),
            "rejection_reason": self.rejection_reason,
            "evaluated_at_et": self.evaluated_at_et,
        }


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------


def _jaccard_distance(a: Sequence[Any], b: Sequence[Any]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return 1.0 - len(sa & sb) / len(sa | sb)


def _edit_distance_norm(a: Sequence[Any], b: Sequence[Any]) -> float:
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 0.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[m] / max(n, m)


def _param_items(c: CreativeCandidate) -> list[str]:
    return [f"{k}={json.dumps(_canon(v), sort_keys=True, default=repr)}" for k, v in sorted(c.parameters.items())]


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("embedding dimension mismatch")
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx < 1e-12 or ny < 1e-12:
        return 1.0
    return _clip01(0.5 * (1.0 - float(np.dot(x, y) / (nx * ny))))


def structural_distance(a: CreativeCandidate, b: CreativeCandidate) -> float:
    """Distance in ``[0, 1]``; ``0`` iff the canonical signatures are equal."""
    if a.canonical_signature() == b.canonical_signature():
        return 0.0
    parts = [
        _edit_distance_norm(a.components, b.components) * 0.5 + _jaccard_distance(a.components, b.components) * 0.5,
        _jaccard_distance(a.relaxed_constraints, b.relaxed_constraints),
        _jaccard_distance(_param_items(a), _param_items(b)),
        0.0 if a.strategy_type == b.strategy_type else 1.0,
    ]
    d = float(np.mean(parts))
    if a.embedding is not None and b.embedding is not None:
        d = 0.5 * d + 0.5 * _cosine_distance(a.embedding, b.embedding)
    # distinct signatures are never reported as distance exactly 0
    return _clip01(max(d, 1e-6))


def novelty_score(candidate: CreativeCandidate, archive: Sequence[CreativeCandidate]) -> float:
    if not archive:
        return 1.0
    sig = candidate.canonical_signature()
    if any(m.canonical_signature() == sig for m in archive):
        return 0.0
    return _clip01(min(structural_distance(candidate, m) for m in archive))


def diversity_score(
    candidate: CreativeCandidate,
    archive: Sequence[CreativeCandidate],
    peers: Sequence[CreativeCandidate] | None = None,
) -> float:
    pool = [m for m in itertools.chain(archive, peers or []) if m is not candidate]
    if not pool:
        return 1.0
    return _clip01(float(np.mean([structural_distance(candidate, m) for m in pool])))


def evaluate_creative_candidate(
    candidate: CreativeCandidate,
    archive: Sequence[CreativeCandidate],
    verifier_fn: Callable[[CreativeCandidate], tuple[bool, float]],
    utility_fn: Callable[[CreativeCandidate], float],
    baseline_score: float,
    generalization_fn: Callable[[CreativeCandidate], float],
    peer_candidates: Sequence[CreativeCandidate] | None = None,
    utility_scale: float = 1.0,
) -> CreativityMetrics:
    if not math.isfinite(float(baseline_score)):
        raise ValueError("baseline_score must be finite")
    if not (math.isfinite(float(utility_scale)) and utility_scale > 0):
        raise ValueError("utility_scale must be finite and > 0")
    novelty = novelty_score(candidate, archive)
    diversity = diversity_score(candidate, archive, peer_candidates)
    try:
        is_valid, correctness = verifier_fn(candidate)
        correctness = float(correctness)
    except Exception:  # a crashing verifier is a failed verifier (fail closed)
        is_valid, correctness = False, 0.0
    if not is_valid or not math.isfinite(correctness) or correctness <= 0.0:
        return CreativityMetrics(
            candidate.candidate_id, novelty, 0.0, 0.0, 0.0, diversity, False, 0.0,
            REJECT_UNVERIFIED, et_now_iso(),
        )
    correctness = _clip01(correctness)
    raw_u = float(utility_fn(candidate))
    if not math.isfinite(raw_u):
        raise ValueError("utility_fn returned a non-finite score")
    gain = raw_u - float(baseline_score)
    utility = 0.0 if gain <= 0 else _clip01(gain / (gain + float(utility_scale)))
    raw_g = float(generalization_fn(candidate))
    if not math.isfinite(raw_g):
        raise ValueError("generalization_fn returned a non-finite score")
    generalization = _clip01(raw_g)
    composite = correctness * (
        _WEIGHTS["novelty"] * novelty
        + _WEIGHTS["utility"] * utility
        + _WEIGHTS["generalization"] * generalization
        + _WEIGHTS["diversity"] * diversity
    )
    return CreativityMetrics(
        candidate.candidate_id, novelty, correctness, utility, generalization, diversity,
        True, _clip01(composite), None, et_now_iso(),
    )


# ---------------------------------------------------------------------------
# Invention engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrimitiveStrategy:
    name: str
    category: str
    default_params: dict[str, Any]
    cost: float = 1.0


@dataclass(frozen=True)
class ConstraintRelaxation:
    name: str
    constraint_key: str
    relaxed_value: Any
    description: str = ""


@dataclass
class EvaluatedCandidate:
    candidate: CreativeCandidate
    metrics: CreativityMetrics


@dataclass
class InventionCycleReport:
    generated_count: int
    deduplicated_count: int
    evaluated_count: int
    verified_count: int
    rejected_incorrect_count: int
    pareto_count: int
    promoted_ids: list[str]
    archive_size: int
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_count": self.generated_count,
            "deduplicated_count": self.deduplicated_count,
            "evaluated_count": self.evaluated_count,
            "verified_count": self.verified_count,
            "rejected_incorrect_count": self.rejected_incorrect_count,
            "pareto_count": self.pareto_count,
            "promoted_ids": list(self.promoted_ids),
            "archive_size": self.archive_size,
            "evaluated_at_et": self.evaluated_at_et,
        }


def _is_verified(m: CreativityMetrics) -> bool:
    return bool(m.verified) and m.correctness > 0.0 and m.rejection_reason is None


class InventionEngine:
    def __init__(self) -> None:
        self.archive: list[CreativeCandidate] = []
        self._seen: set[str] = set()

    def add_to_archive(self, candidate: CreativeCandidate) -> bool:
        sig = candidate.canonical_signature()
        if sig in self._seen:
            return False
        self._seen.add(sig)
        self.archive.append(candidate)
        return True

    # -- generation ---------------------------------------------------------
    def generate_candidates(
        self,
        seed_candidates: Sequence[CreativeCandidate],
        primitives: Sequence[PrimitiveStrategy],
        relaxations: Sequence[ConstraintRelaxation],
        max_candidates: int = 24,
        rng_seed: int = 42,
    ) -> list[CreativeCandidate]:
        if max_candidates < 0:
            raise ValueError("max_candidates must be >= 0")
        rng = np.random.default_rng(rng_seed)
        known = set(self._seen) | {c.canonical_signature() for c in self.archive}
        batch: list[CreativeCandidate] = []

        def push(c: CreativeCandidate) -> None:
            sig = c.canonical_signature()
            if sig in known or len(batch) >= max_candidates:
                return
            known.add(sig)
            batch.append(c)

        def next_id() -> str:
            return f"cand-{rng_seed}-{len(batch):03d}"

        seeds = list(seed_candidates)
        prims = list(primitives)
        rels = list(relaxations)
        attempts = 0
        while len(batch) < max_candidates and attempts < max_candidates * 40 + 40:
            attempts += 1
            move = int(rng.integers(0, 3))
            if move == 0 and len(prims) >= 2:  # compose primitives
                k = int(rng.integers(2, min(3, len(prims)) + 1))
                idx = rng.choice(len(prims), size=k, replace=False)
                chosen = [prims[int(i)] for i in idx]
                params: dict[str, Any] = {}
                for pr in chosen:
                    for key, val in pr.default_params.items():
                        params[key] = val
                relaxed: tuple[str, ...] = ()
                if rels and rng.random() < 0.5:
                    r = rels[int(rng.integers(0, len(rels)))]
                    params[r.constraint_key] = r.relaxed_value
                    relaxed = (r.name,)
                push(CreativeCandidate(
                    next_id(), "composition", tuple(p.name for p in chosen), params, relaxed,
                    description="composition of " + "+".join(p.name for p in chosen),
                ))
            elif move == 1 and seeds:  # parameter / architecture tweak
                base = seeds[int(rng.integers(0, len(seeds)))]
                params = dict(base.parameters)
                numeric = [k for k, v in sorted(params.items()) if isinstance(v, (int, float)) and not isinstance(v, bool)]
                comps = list(base.components)
                if numeric and rng.random() < 0.7:
                    key = numeric[int(rng.integers(0, len(numeric)))]
                    factor = float(rng.choice([0.5, 0.75, 1.5, 2.0]))
                    v = params[key] * factor
                    params[key] = int(round(v)) if isinstance(base.parameters[key], int) else round(v, 6)
                elif prims:
                    extra = prims[int(rng.integers(0, len(prims)))]
                    comps = comps + [extra.name] if extra.name not in comps else comps[::-1]
                push(CreativeCandidate(
                    next_id(), base.strategy_type, tuple(comps), params, base.relaxed_constraints,
                    embedding=base.embedding, description=f"tweak of {base.candidate_id}",
                ))
            elif move == 2 and rels and (seeds or prims):  # constraint relaxation
                r = rels[int(rng.integers(0, len(rels)))]
                if seeds:
                    base = seeds[int(rng.integers(0, len(seeds)))]
                    comps, params, stype = base.components, dict(base.parameters), base.strategy_type
                    relaxed_set = set(base.relaxed_constraints)
                else:
                    p0 = prims[int(rng.integers(0, len(prims)))]
                    comps, params, stype, relaxed_set = (p0.name,), dict(p0.default_params), "relaxation", set()
                params[r.constraint_key] = r.relaxed_value
                relaxed_set.add(r.name)
                push(CreativeCandidate(
                    next_id(), stype, tuple(comps), params, tuple(sorted(relaxed_set)),
                    description=f"relax {r.name}",
                ))
        return batch

    # -- selection ----------------------------------------------------------
    def pareto_frontier_discoveries(
        self,
        evaluated: Sequence[EvaluatedCandidate],
        axes: Sequence[str] = PARETO_AXES,
    ) -> list[EvaluatedCandidate]:
        axes = tuple(axes)
        if not axes or any(a not in PARETO_AXES + ("correctness",) for a in axes):
            raise ValueError(f"axes must be a non-empty subset of {PARETO_AXES + ('correctness',)}")
        pool = [e for e in evaluated if _is_verified(e.metrics)]
        vec = [tuple(float(getattr(e.metrics, a)) for a in axes) for e in pool]

        def dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
            return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

        front = [
            pool[i] for i in range(len(pool))
            if not any(dominates(vec[j], vec[i]) for j in range(len(pool)) if j != i)
        ]
        return sorted(front, key=lambda e: (-e.metrics.composite_score, e.candidate.candidate_id))

    def promote_discoveries(
        self,
        evaluated: Sequence[EvaluatedCandidate],
        min_utility: float = 0.05,
        min_novelty: float = 0.1,
        min_correctness: float = 1.0,
        min_generalization: float = 0.0,
    ) -> list[EvaluatedCandidate]:
        promoted: list[EvaluatedCandidate] = []
        for e in self.pareto_frontier_discoveries(evaluated):
            m = e.metrics
            if (
                m.utility >= min_utility
                and m.novelty >= min_novelty
                and m.correctness >= min_correctness
                and m.generalization >= min_generalization
                and self.add_to_archive(e.candidate)
            ):
                promoted.append(e)
        return promoted

    def run_invention_cycle(
        self,
        seed_candidates: Sequence[CreativeCandidate],
        primitives: Sequence[PrimitiveStrategy],
        relaxations: Sequence[ConstraintRelaxation],
        verifier_fn: Callable[[CreativeCandidate], tuple[bool, float]],
        utility_fn: Callable[[CreativeCandidate], float],
        baseline_score: float,
        generalization_fn: Callable[[CreativeCandidate], float],
        max_candidates: int = 24,
        rng_seed: int = 42,
        utility_scale: float = 1.0,
        min_utility: float = 0.05,
        min_novelty: float = 0.1,
        min_correctness: float = 1.0,
        min_generalization: float = 0.0,
    ) -> tuple[InventionCycleReport, list[EvaluatedCandidate]]:
        raw_target = max_candidates
        batch = self.generate_candidates(seed_candidates, primitives, relaxations, raw_target, rng_seed)
        snapshot = list(self.archive)
        evaluated = [
            EvaluatedCandidate(
                c,
                evaluate_creative_candidate(
                    c, snapshot, verifier_fn, utility_fn, baseline_score, generalization_fn,
                    peer_candidates=[p for p in batch if p is not c], utility_scale=utility_scale,
                ),
            )
            for c in batch
        ]
        front = self.pareto_frontier_discoveries(evaluated)
        promoted = self.promote_discoveries(
            evaluated, min_utility, min_novelty, min_correctness, min_generalization
        )
        report = InventionCycleReport(
            generated_count=len(batch),
            deduplicated_count=len({c.canonical_signature() for c in batch}),
            evaluated_count=len(evaluated),
            verified_count=sum(1 for e in evaluated if _is_verified(e.metrics)),
            rejected_incorrect_count=sum(1 for e in evaluated if not _is_verified(e.metrics)),
            pareto_count=len(front),
            promoted_ids=[e.candidate.candidate_id for e in promoted],
            archive_size=len(self.archive),
            evaluated_at_et=et_now_iso(),
        )
        return report, evaluated


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def to_spine_payload(report: InventionCycleReport, evaluated: Sequence[EvaluatedCandidate] = ()) -> dict[str, Any]:
    return {
        "subsystem": SUBSYSTEM_NAME,
        "schema_version": SCHEMA_VERSION,
        "generated_at_et": et_now_iso(),
        "spine_available": spine_available(),
        "kind": type(report).__name__,
        "body": report.to_dict(),
        "candidates": [e.metrics.to_dict() for e in evaluated],
    }


def build_subsystem_report(rng_seed: int = 42) -> dict[str, Any]:
    """Self-contained invention cycle over a synthetic task with a real verifier."""
    primitives = [
        PrimitiveStrategy("sort", "order", {"depth": 2}),
        PrimitiveStrategy("hash", "index", {"buckets": 8}),
        PrimitiveStrategy("prune", "filter", {"threshold": 4}),
        PrimitiveStrategy("cache", "memo", {"size": 16}),
    ]
    relaxations = [
        ConstraintRelaxation("allow_approx", "tolerance", 2, "accept approximate answers"),
        ConstraintRelaxation("allow_reorder", "ordered", False, "do not require input order"),
    ]
    seed = CreativeCandidate("seed-0", "composition", ("sort",), {"depth": 2}, ())

    def verifier(c: CreativeCandidate) -> tuple[bool, float]:
        ok = c.parameters.get("tolerance", 0) <= 2 and ("sort" in c.components or "hash" in c.components)
        return bool(ok), 1.0 if ok else 0.0

    def utility(c: CreativeCandidate) -> float:
        return 0.2 * len(c.components) + 0.1 * len(c.relaxed_constraints)

    def generalization(c: CreativeCandidate) -> float:
        return min(1.0, 0.25 * len(set(c.components)) + 0.25)

    engine = InventionEngine()
    engine.add_to_archive(seed)
    rep, ev = engine.run_invention_cycle(
        [seed], primitives, relaxations, verifier, utility, 0.2, generalization, rng_seed=rng_seed
    )
    return to_spine_payload(rep, ev)
