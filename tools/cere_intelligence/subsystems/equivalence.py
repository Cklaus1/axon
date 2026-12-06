"""#28 ``cere/equivalence`` — Intelligence Equivalence at seven levels.

structural < mathematical < numerical < representational < causal < behavioral < generalization,
each with an explicit tolerance in :class:`ToleranceContract` and a dedicated verifier.  Assets are
plain dicts (or :class:`EquivalenceAsset`) carrying whichever evidence each level needs; a level
whose evidence is missing on either side FAILS (fail-closed) rather than passing vacuously.

Standalone: standard library + numpy.  ``spine`` is imported lazily.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:  # lazy / optional
    from . import spine as _spine
except ImportError:  # pragma: no cover
    _spine = None

SUBSYSTEM_ID = "cere/equivalence"
SUBSYSTEM_NUMBER = 28
SPINE_AVAILABLE = _spine is not None
ET_ZONE = ZoneInfo("America/New_York")


def now_et_iso() -> str:
    return datetime.now(ET_ZONE).isoformat(timespec="seconds")


class EquivalenceLevel(str, Enum):
    STRUCTURAL = "structural"
    MATHEMATICAL = "mathematical"
    NUMERICAL = "numerical"
    REPRESENTATIONAL = "representational"
    CAUSAL = "causal"
    BEHAVIORAL = "behavioral"
    GENERALIZATION = "generalization"


ALL_LEVELS: tuple[EquivalenceLevel, ...] = tuple(EquivalenceLevel)


@dataclass(frozen=True)
class ToleranceContract:
    """Explicit pass thresholds for every level."""

    numerical_atol: float = 1e-6
    numerical_rtol: float = 1e-5
    math_atol: float = 1e-9
    min_cka: float = 0.99
    max_procrustes_disparity: float = 0.05
    max_causal_ate_diff: float = 1e-3
    max_causal_output_diff: float = 1e-3
    min_behavioral_agreement: float = 0.95
    max_behavioral_tv: float = 0.1
    max_generalization_gap: float = 0.05

    def __post_init__(self) -> None:
        for k, v in asdict(self).items():
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"ToleranceContract.{k} must be finite and >= 0; got {v!r}")
        for k in ("min_cka", "min_behavioral_agreement"):
            if getattr(self, k) > 1.0:
                raise ValueError(f"ToleranceContract.{k} must be <= 1")


@dataclass
class LevelResult:
    level: str
    passed: bool
    metrics: dict[str, float]
    detail: str = ""


@dataclass
class EquivalenceReport:
    results: dict[str, LevelResult]
    equivalent: bool
    levels_checked: tuple[str, ...]
    failed_levels: tuple[str, ...]
    timestamp_et: str = field(default_factory=now_et_iso)
    subsystem_id: str = SUBSYSTEM_ID
    subsystem_number: int = SUBSYSTEM_NUMBER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EquivalenceAsset:
    """Convenience container; any Mapping with the same keys is accepted too."""

    asset_id: str = ""
    graph: Mapping[str, Any] | None = None  # {"nodes": {id: {"type","shape"}}, "edges": [(u, v)]}
    linear_maps: Sequence[np.ndarray] | None = None  # applied left-to-right: x -> M_n ... M_1 x
    polynomial: Mapping[int, Any] | None = None  # {degree: coefficient}
    outputs: np.ndarray | None = None  # numerical probe outputs
    activations: np.ndarray | None = None  # (N, D) representations
    interventions: Mapping[str, Any] | None = None  # {name: scalar-or-vector interventional output}
    baseline_output: Any = None  # observational output for ATE
    predictions: Sequence[Any] | None = None
    probabilities: np.ndarray | None = None  # (N, C)
    split_accuracy: Mapping[str, float] | None = None  # {split: accuracy}


def _get(asset: Any, key: str) -> Any:
    if isinstance(asset, Mapping):
        return asset.get(key)
    return getattr(asset, key, None)


def _arr(name: str, x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN/Inf")
    return a


def _missing(level: EquivalenceLevel, what: str) -> LevelResult:
    return LevelResult(level.value, False, {}, f"missing evidence: {what}")


# ---------------------------------------------------------------------------
# 1. structural
# ---------------------------------------------------------------------------
def canonical_graph_fingerprint(graph: Mapping[str, Any]) -> str:
    """Isomorphism-invariant (Weisfeiler-Lehman, 1-WL) fingerprint of a typed/shaped DAG."""
    nodes = graph["nodes"]
    edges = [tuple(e) for e in graph.get("edges", ())]
    for u, v in edges:
        if u not in nodes or v not in nodes:
            raise ValueError(f"edge ({u!r}, {v!r}) references an unknown node")
    labels = {n: json.dumps([nodes[n].get("type"), list(nodes[n].get("shape", ()))], sort_keys=True) for n in nodes}
    preds: dict[Any, list[Any]] = {n: [] for n in nodes}
    succs: dict[Any, list[Any]] = {n: [] for n in nodes}
    for u, v in edges:
        succs[u].append(v)
        preds[v].append(u)

    def h(s: str) -> str:
        return hashlib.sha256(s.encode()).hexdigest()[:16]

    cur = {n: h(labels[n]) for n in nodes}
    for _ in range(max(1, len(nodes))):
        cur = {
            n: h(cur[n] + "|" + ",".join(sorted(cur[p] for p in preds[n])) + "|" + ",".join(sorted(cur[s] for s in succs[n])))
            for n in nodes
        }
    return h(f"{len(nodes)}:{len(edges)}:" + ",".join(sorted(cur.values())))


def check_structural_equivalence(a: Any, b: Any, contract: ToleranceContract | None = None) -> LevelResult:
    ga, gb = _get(a, "graph"), _get(b, "graph")
    if ga is None or gb is None:
        return _missing(EquivalenceLevel.STRUCTURAL, "graph")
    if len(ga["nodes"]) == 0 or len(gb["nodes"]) == 0:
        return LevelResult("structural", False, {}, "empty graph: no structural evidence (fail closed)")
    fa, fb = canonical_graph_fingerprint(ga), canonical_graph_fingerprint(gb)
    same_n = len(ga["nodes"]) == len(gb["nodes"])
    same_e = len(ga.get("edges", ())) == len(gb.get("edges", ()))
    return LevelResult(
        "structural",
        fa == fb,
        {"num_nodes_match": float(same_n), "num_edges_match": float(same_e), "fingerprint_match": float(fa == fb)},
        f"{fa} vs {fb}",
    )


# ---------------------------------------------------------------------------
# 2. mathematical
# ---------------------------------------------------------------------------
def compose_linear_maps(maps: Sequence[np.ndarray]) -> np.ndarray:
    """Left-to-right pipeline [W1, W2, ...] -> W_n ... W2 W1."""
    if len(maps) == 0:
        raise ValueError("no linear maps")
    out = _arr("W0", maps[0])
    for i, w in enumerate(maps[1:], 1):
        w = _arr(f"W{i}", w)
        if w.ndim != 2 or out.ndim != 2 or w.shape[1] != out.shape[0]:
            raise ValueError(f"incompatible shapes in composition at stage {i}: {w.shape} @ {out.shape}")
        out = w @ out
    return out


def check_mathematical_equivalence(a: Any, b: Any, contract: ToleranceContract | None = None) -> LevelResult:
    c = contract or ToleranceContract()
    la, lb = _get(a, "linear_maps"), _get(b, "linear_maps")
    pa, pb = _get(a, "polynomial"), _get(b, "polynomial")
    if la is not None and lb is not None:
        ma, mb = compose_linear_maps(la), compose_linear_maps(lb)
        if ma.shape != mb.shape:
            return LevelResult("mathematical", False, {}, f"composed shapes differ {ma.shape} vs {mb.shape}")
        if ma.size == 0:
            return LevelResult("mathematical", False, {}, "empty composed linear map: no evidence (fail closed)")
        err = float(np.max(np.abs(ma - mb)))
        return LevelResult("mathematical", err <= c.math_atol, {"max_abs_coeff_diff": err})
    if pa is not None and pb is not None:
        from fractions import Fraction

        def canon(p: Mapping[int, Any]) -> dict[int, Fraction]:
            out = {}
            for k, v in p.items():
                fv = Fraction(v) if not isinstance(v, float) else Fraction(v).limit_denominator(10**12)
                if fv != 0:
                    out[int(k)] = fv
            return out

        ca, cb = canon(pa), canon(pb)
        keys = set(ca) | set(cb)
        diff = max((abs(float(ca.get(k, 0) - cb.get(k, 0))) for k in keys), default=0.0)
        return LevelResult("mathematical", ca == cb, {"max_abs_coeff_diff": float(diff)}, "exact rational coefficient equality")
    return _missing(EquivalenceLevel.MATHEMATICAL, "linear_maps or polynomial on both assets")


# ---------------------------------------------------------------------------
# 3. numerical
# ---------------------------------------------------------------------------
def check_numerical_equivalence(a: Any, b: Any, contract: ToleranceContract | None = None) -> LevelResult:
    c = contract or ToleranceContract()
    oa, ob = _get(a, "outputs"), _get(b, "outputs")
    if oa is None or ob is None:
        return _missing(EquivalenceLevel.NUMERICAL, "outputs")
    x, y = _arr("outputs_a", oa), _arr("outputs_b", ob)
    if x.shape != y.shape:
        return LevelResult("numerical", False, {}, f"shape mismatch {x.shape} vs {y.shape}")
    if x.size == 0:
        return LevelResult("numerical", False, {}, "empty outputs: no evidence (fail closed)")
    d = np.abs(x - y)
    max_abs = float(d.max())
    max_rel = float(np.max(d / (np.abs(y) + 1e-12)))
    rmse = float(np.sqrt(np.mean(d**2)))
    ok = bool(np.all(d <= c.numerical_atol + c.numerical_rtol * np.abs(y)))
    return LevelResult("numerical", ok, {"max_abs_err": max_abs, "max_rel_err": max_rel, "rmse": rmse})


# ---------------------------------------------------------------------------
# 4. representational
# ---------------------------------------------------------------------------
def _center(name: str, x: Any) -> np.ndarray:
    a = _arr(name, x)
    if a.ndim != 2 or a.shape[0] < 2:
        raise ValueError(f"{name} must be (N>=2, D)")
    return a - a.mean(axis=0, keepdims=True)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """``||Yc^T Xc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F)``; invariant to orthogonal maps and isotropic scale."""
    xc, yc = _center("X", X), _center("Y", Y)
    if xc.shape[0] != yc.shape[0]:
        raise ValueError("X and Y must have the same number of samples")
    num = np.linalg.norm(yc.T @ xc, "fro") ** 2
    den = np.linalg.norm(xc.T @ xc, "fro") * np.linalg.norm(yc.T @ yc, "fro")
    if den <= 1e-300:
        raise ValueError("CKA undefined for constant representations")
    return float(min(1.0, max(0.0, num / den)))


def procrustes_disparity(X: np.ndarray, Y: np.ndarray) -> float:
    """Orthogonal Procrustes: centre, unit-Frobenius normalise, zero-pad to equal width, ``R = U V^T``."""
    xc, yc = _center("X", X), _center("Y", Y)
    if xc.shape[0] != yc.shape[0]:
        raise ValueError("X and Y must have the same number of samples")
    nx, ny = np.linalg.norm(xc, "fro"), np.linalg.norm(yc, "fro")
    if nx <= 1e-300 or ny <= 1e-300:
        raise ValueError("Procrustes undefined for constant representations")
    xn, yn = xc / nx, yc / ny
    d = max(xn.shape[1], yn.shape[1])
    xn = np.pad(xn, ((0, 0), (0, d - xn.shape[1])))
    yn = np.pad(yn, ((0, 0), (0, d - yn.shape[1])))
    u, _, vt = np.linalg.svd(xn.T @ yn)
    r = u @ vt
    return float(np.linalg.norm(xn @ r - yn, "fro") ** 2)


def check_representational_equivalence(a: Any, b: Any, contract: ToleranceContract | None = None) -> LevelResult:
    c = contract or ToleranceContract()
    xa, xb = _get(a, "activations"), _get(b, "activations")
    if xa is None or xb is None:
        return _missing(EquivalenceLevel.REPRESENTATIONAL, "activations")
    cka = linear_cka(xa, xb)
    disp = procrustes_disparity(xa, xb)
    return LevelResult(
        "representational",
        bool(cka >= c.min_cka and disp <= c.max_procrustes_disparity),
        {"linear_cka": cka, "procrustes_disparity": disp},
    )


# ---------------------------------------------------------------------------
# 5. causal
# ---------------------------------------------------------------------------
def check_causal_equivalence(a: Any, b: Any, contract: ToleranceContract | None = None) -> LevelResult:
    c = contract or ToleranceContract()
    ia, ib = _get(a, "interventions"), _get(b, "interventions")
    if not ia or not ib:
        return _missing(EquivalenceLevel.CAUSAL, "interventions")
    if set(ia) != set(ib):
        return LevelResult("causal", False, {}, f"intervention sets differ: {sorted(set(ia) ^ set(ib))}")
    max_diff, ate_diff = 0.0, 0.0
    ba, bb = _get(a, "baseline_output"), _get(b, "baseline_output")
    for k in sorted(ia):
        va, vb = _arr(f"do({k})_a", ia[k]), _arr(f"do({k})_b", ib[k])
        if va.shape != vb.shape:
            return LevelResult("causal", False, {}, f"do({k}) output shapes differ")
        if va.size == 0:
            return LevelResult("causal", False, {}, f"do({k}) has empty output: no evidence (fail closed)")
        max_diff = max(max_diff, float(np.max(np.abs(va - vb))))
        if ba is not None and bb is not None:
            ea, eb = va - _arr("baseline_a", ba), vb - _arr("baseline_b", bb)
            if ea.shape != eb.shape:
                return LevelResult("causal", False, {}, f"do({k}) effect shapes differ")
            ate_diff = max(ate_diff, float(np.max(np.abs(ea - eb))))
    return LevelResult(
        "causal",
        bool(max_diff <= c.max_causal_output_diff and ate_diff <= c.max_causal_ate_diff),
        {"max_interventional_diff": max_diff, "max_ate_diff": ate_diff},
    )


# ---------------------------------------------------------------------------
# 6. behavioral
# ---------------------------------------------------------------------------
def check_behavioral_equivalence(a: Any, b: Any, contract: ToleranceContract | None = None) -> LevelResult:
    c = contract or ToleranceContract()
    pa, pb = _get(a, "predictions"), _get(b, "predictions")
    if pa is None or pb is None:
        return _missing(EquivalenceLevel.BEHAVIORAL, "predictions")
    if len(pa) != len(pb) or len(pa) == 0:
        return LevelResult("behavioral", False, {}, "prediction suites must be non-empty and equal length")
    agree = float(np.mean([x == y for x, y in zip(pa, pb)]))
    metrics = {"agreement_rate": agree}
    ok = agree >= c.min_behavioral_agreement
    qa, qb = _get(a, "probabilities"), _get(b, "probabilities")
    if qa is not None and qb is not None:
        p, q = _arr("probabilities_a", qa), _arr("probabilities_b", qb)
        if p.shape != q.shape or p.ndim != 2 or p.shape[0] != len(pa):
            return LevelResult("behavioral", False, metrics, "probability shapes invalid")
        if np.any(p < 0) or np.any(q < 0) or not (np.allclose(p.sum(1), 1, atol=1e-6) and np.allclose(q.sum(1), 1, atol=1e-6)):
            return LevelResult("behavioral", False, metrics, "probabilities must be non-negative and sum to 1")
        tv = float(np.mean(0.5 * np.abs(p - q).sum(1)))
        eps = 1e-12
        kl = float(np.mean(np.sum(p * (np.log(p + eps) - np.log(q + eps)), axis=1)))
        metrics.update({"mean_total_variation": tv, "mean_kl_divergence": kl})
        ok = ok and tv <= c.max_behavioral_tv
    return LevelResult("behavioral", bool(ok), metrics)


# ---------------------------------------------------------------------------
# 7. generalization
# ---------------------------------------------------------------------------
def check_generalization_equivalence(a: Any, b: Any, contract: ToleranceContract | None = None) -> LevelResult:
    c = contract or ToleranceContract()
    sa, sb = _get(a, "split_accuracy"), _get(b, "split_accuracy")
    if not sa or not sb:
        return _missing(EquivalenceLevel.GENERALIZATION, "split_accuracy")
    if set(sa) != set(sb):
        return LevelResult("generalization", False, {}, f"split sets differ: {sorted(set(sa) ^ set(sb))}")
    gaps = {}
    for k in sorted(sa):
        for v in (sa[k], sb[k]):
            if not (isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValueError(f"split accuracy for {k!r} must be finite in [0, 1]")
        gaps[k] = abs(float(sa[k]) - float(sb[k]))
    worst = max(gaps.values())
    return LevelResult(
        "generalization",
        worst <= c.max_generalization_gap,
        {"max_split_gap": worst, "mean_split_gap": float(np.mean(list(gaps.values())))},
        f"worst split: {max(gaps, key=gaps.get)}",
    )


_CHECKERS = {
    EquivalenceLevel.STRUCTURAL: check_structural_equivalence,
    EquivalenceLevel.MATHEMATICAL: check_mathematical_equivalence,
    EquivalenceLevel.NUMERICAL: check_numerical_equivalence,
    EquivalenceLevel.REPRESENTATIONAL: check_representational_equivalence,
    EquivalenceLevel.CAUSAL: check_causal_equivalence,
    EquivalenceLevel.BEHAVIORAL: check_behavioral_equivalence,
    EquivalenceLevel.GENERALIZATION: check_generalization_equivalence,
}


def _coerce_levels(levels: Any) -> tuple[EquivalenceLevel, ...]:
    if levels is None:
        return ALL_LEVELS
    if isinstance(levels, (str, EquivalenceLevel)):
        levels = [levels]
    out = tuple(EquivalenceLevel(l) for l in levels)
    if not out:
        raise ValueError("levels must be non-empty")
    return out


def verify_equivalence(
    asset_a: Any,
    asset_b: Any,
    levels: Sequence[EquivalenceLevel | str] | EquivalenceLevel | None = None,
    contract: ToleranceContract | None = None,
) -> EquivalenceReport:
    """Check every requested level (default: all 7).  ``equivalent`` iff every level passes."""
    c = contract or ToleranceContract()
    lv = _coerce_levels(levels)
    results = {l.value: _CHECKERS[l](asset_a, asset_b, c) for l in lv}
    failed = tuple(k for k, r in results.items() if not r.passed)
    return EquivalenceReport(results, not failed, tuple(l.value for l in lv), failed)


# ---------------------------------------------------------------------------
# deduplication
# ---------------------------------------------------------------------------
@dataclass
class LibraryAsset:
    asset_id: str
    param_cost: float = 0.0
    quality_score: float = 0.0
    evidence: Any = None  # EquivalenceAsset or Mapping


@dataclass
class DeduplicationReport:
    level: str
    canonical_assets: tuple[LibraryAsset, ...]
    duplicate_to_canonical: dict[str, str]
    equivalence_classes: tuple[tuple[str, ...], ...]
    duplicates_removed: int
    timestamp_et: str = field(default_factory=now_et_iso)


def deduplicate_equivalent_assets(
    assets: Sequence[LibraryAsset],
    level: EquivalenceLevel = EquivalenceLevel.BEHAVIORAL,
    contract: ToleranceContract | None = None,
) -> DeduplicationReport:
    """Union assets that are pairwise-equivalent at ``level`` (transitively), choose one canonical each.

    Canonical = lowest ``param_cost``, then highest ``quality_score``, then lexicographically smallest id.
    """
    level = EquivalenceLevel(level)
    c = contract or ToleranceContract()
    ids = [a.asset_id for a in assets]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate asset_id values")
    for a in assets:
        if not (math.isfinite(a.param_cost) and math.isfinite(a.quality_score)):
            raise ValueError(f"asset {a.asset_id!r}: non-finite cost/quality")
    parent = list(range(len(assets)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    checker = _CHECKERS[level]
    for i in range(len(assets)):
        for j in range(i + 1, len(assets)):
            if find(i) != find(j) and checker(assets[i].evidence, assets[j].evidence, c).passed:
                parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(assets)):
        groups.setdefault(find(i), []).append(i)
    canon: list[LibraryAsset] = []
    mapping: dict[str, str] = {}
    classes: list[tuple[str, ...]] = []
    for members in groups.values():
        best = min((assets[m] for m in members), key=lambda a: (a.param_cost, -a.quality_score, a.asset_id))
        canon.append(best)
        classes.append(tuple(sorted(assets[m].asset_id for m in members)))
        for m in members:
            if assets[m].asset_id != best.asset_id:
                mapping[assets[m].asset_id] = best.asset_id
    canon.sort(key=lambda a: a.asset_id)
    classes.sort()
    return DeduplicationReport(level.value, tuple(canon), mapping, tuple(classes), len(mapping))
