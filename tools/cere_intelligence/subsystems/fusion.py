"""CERE subsystem #20 ``cere/fusion`` -- capability fusion.

Real numpy TIES-Merging and DARE delta fusion, a super-additive / Pareto gain
gate that refuses fusions that are not genuinely better than their donors, and a
unified ``fuse_capabilities`` entry point covering all eight fusion modes.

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
SUBSYSTEM_ID = "cere/fusion"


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


class FusionMode(str, Enum):
    STRATEGY = "strategy"
    FEATURE = "feature"
    NEURAL = "neural"
    MATHEMATICAL = "mathematical"
    EXPERT = "expert"
    KNOWLEDGE = "knowledge"
    DISTILLATION = "distillation"
    RUNTIME = "runtime"


# --------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------- #
def _real(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v}")
    return v


def _validate_deltas(deltas: Sequence[np.ndarray]) -> list[np.ndarray]:
    if deltas is None or len(deltas) == 0:
        raise ValueError("deltas must be a non-empty sequence")
    arrs: list[np.ndarray] = []
    for i, d in enumerate(deltas):
        try:
            a = np.asarray(d, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"delta[{i}] is not numeric: {exc}") from exc
        if a.size == 0:
            raise ValueError(f"delta[{i}] is empty")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"delta[{i}] contains NaN/Inf")
        arrs.append(a)
    shape = arrs[0].shape
    for i, a in enumerate(arrs):
        if a.shape != shape:
            raise ValueError(f"delta[{i}] shape {a.shape} != delta[0] shape {shape}")
    return arrs


def _validate_weights(weights: Optional[Sequence[float]], n: int) -> np.ndarray:
    if weights is None:
        return np.ones(n, dtype=np.float64)
    w = np.asarray([_real(f"weights[{i}]", x) for i, x in enumerate(weights)], dtype=np.float64)
    if w.shape != (n,):
        raise ValueError(f"expected {n} weights, got {w.size}")
    if np.any(w <= 0):
        raise ValueError("weights must be strictly positive")
    return w


# --------------------------------------------------------------------------- #
# TIES-Merging
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class TiesMergeResult:
    merged_delta: np.ndarray
    elected_sign: np.ndarray
    agreeing_donor_counts: np.ndarray
    trimmed_sparsity_per_donor: tuple[float, ...]
    density: float
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": SUBSYSTEM_ID,
            "merged_delta": self.merged_delta.tolist(),
            "elected_sign": self.elected_sign.tolist(),
            "agreeing_donor_counts": self.agreeing_donor_counts.tolist(),
            "trimmed_sparsity_per_donor": list(self.trimmed_sparsity_per_donor),
            "density": self.density,
            "timestamp_et": self.timestamp_et,
        }


def _trim_top_k(delta: np.ndarray, density: float) -> np.ndarray:
    flat = delta.ravel()
    k = max(1, math.ceil(density * flat.size))
    if k >= flat.size:
        return delta.copy()
    mag = np.abs(flat)
    if not np.any(mag):
        return np.zeros_like(delta)
    # stable sort on -|x| => deterministic tie-break by lowest flat index
    keep = np.argsort(-mag, kind="stable")[:k]
    out = np.zeros_like(flat)
    out[keep] = flat[keep]
    return out.reshape(delta.shape)


def ties_merge(
    deltas: Sequence[np.ndarray],
    density: float = 0.2,
    weights: Optional[Sequence[float]] = None,
    rescale: bool = False,
) -> TiesMergeResult:
    """Trim -> elect sign -> disjoint mean.

    The disjoint mean averages ONLY over donors whose trimmed entry is non-zero
    and agrees with the elected sign; the denominator is the weight sum of those
    agreeing donors (disagreeing / trimmed donors do not dilute the result).

    ``rescale=True`` rescales the merged delta so its L2 norm equals the weighted
    mean of the donors' original (pre-trim) L2 norms, countering trim shrinkage.
    """
    arrs = _validate_deltas(deltas)
    dens = _real("density", density)
    if not 0.0 < dens <= 1.0:
        raise ValueError("density must be in (0, 1]")
    w = _validate_weights(weights, len(arrs))

    trimmed = np.stack([_trim_top_k(a, dens) for a in arrs])  # (D, ...)
    wb = w.reshape((-1,) + (1,) * (trimmed.ndim - 1))
    weighted_sum = np.sum(wb * trimmed, axis=0)
    elected = np.sign(weighted_sum)  # +1 / -1 / 0 (exact tie)

    agree = (trimmed != 0) & (np.sign(trimmed) == elected[None, ...]) & (elected != 0)[None, ...]
    denom = np.sum(wb * agree, axis=0)
    numer = np.sum(wb * trimmed * agree, axis=0)
    merged = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
    counts = np.sum(agree, axis=0).astype(np.int64)

    if rescale:
        norm_m = float(np.linalg.norm(merged))
        if norm_m > 0.0:
            target = float(np.sum(w * np.array([np.linalg.norm(a) for a in arrs])) / np.sum(w))
            merged = merged * (target / norm_m)

    sparsity = tuple(float(np.mean(t == 0)) for t in trimmed)
    res = TiesMergeResult(
        merged_delta=merged,
        elected_sign=elected.astype(np.int8),
        agreeing_donor_counts=counts,
        trimmed_sparsity_per_donor=sparsity,
        density=dens,
        timestamp_et=_now_et(),
    )
    _emit("cere/fusion.ties", {"subsystem": SUBSYSTEM_ID, "density": dens,
                               "donors": len(arrs), "timestamp_et": res.timestamp_et})
    return res


# --------------------------------------------------------------------------- #
# DARE
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class DareMergeResult:
    merged_delta: np.ndarray
    drop_rate: float
    seed: int
    kept_fraction_per_donor: tuple[float, ...]
    used_ties: bool
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": SUBSYSTEM_ID,
            "merged_delta": self.merged_delta.tolist(),
            "drop_rate": self.drop_rate,
            "seed": self.seed,
            "kept_fraction_per_donor": list(self.kept_fraction_per_donor),
            "used_ties": self.used_ties,
            "timestamp_et": self.timestamp_et,
        }


def dare_merge(
    deltas: Sequence[np.ndarray],
    drop_rate: float = 0.5,
    weights: Optional[Sequence[float]] = None,
    seed: int = 42,
    use_ties: bool = False,
    ties_density: float = 1.0,
) -> DareMergeResult:
    """Drop-And-REscale: Bernoulli-drop delta entries, rescale survivors by
    ``1/(1-drop_rate)`` (unbiased), then weighted-mean or TIES-combine."""
    arrs = _validate_deltas(deltas)
    p = _real("drop_rate", drop_rate)
    if not 0.0 <= p < 1.0:
        raise ValueError("drop_rate must satisfy 0 <= drop_rate < 1")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    w = _validate_weights(weights, len(arrs))
    rng = np.random.default_rng(int(seed))
    scale = 1.0 / (1.0 - p)
    dropped: list[np.ndarray] = []
    kept: list[float] = []
    for a in arrs:
        mask = rng.random(a.shape) >= p  # keep with probability 1-p
        dropped.append(np.where(mask, a * scale, 0.0))
        kept.append(float(np.mean(mask)))
    if use_ties:
        merged = ties_merge(dropped, density=ties_density, weights=w).merged_delta
    else:
        merged = np.tensordot(w / np.sum(w), np.stack(dropped), axes=1)
    res = DareMergeResult(
        merged_delta=merged,
        drop_rate=p,
        seed=int(seed),
        kept_fraction_per_donor=tuple(kept),
        used_ties=bool(use_ties),
        timestamp_et=_now_et(),
    )
    _emit("cere/fusion.dare", {"subsystem": SUBSYSTEM_ID, "drop_rate": p,
                               "donors": len(arrs), "timestamp_et": res.timestamp_et})
    return res


# --------------------------------------------------------------------------- #
# Super-additive / Pareto gain gate
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DonorMetrics:
    donor_id: str
    score: float
    cost_usd: float
    latency_ms: float = 0.0


@dataclass(frozen=True)
class FusionGainDecision:
    accepted: bool
    is_super_additive: bool
    is_strict_pareto: bool
    valid_inputs: bool
    best_donor_id: Optional[str]
    best_donor_score: Optional[float]
    gain_over_best_donor: Optional[float]
    cost_delta_vs_cheapest_donor: Optional[float]
    dominated_by: tuple[str, ...]
    strictly_dominates_any: bool
    reasons: tuple[str, ...]
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subsystem": SUBSYSTEM_ID,
            "accepted": self.accepted,
            "is_super_additive": self.is_super_additive,
            "is_strict_pareto": self.is_strict_pareto,
            "valid_inputs": self.valid_inputs,
            "best_donor_id": self.best_donor_id,
            "best_donor_score": self.best_donor_score,
            "gain_over_best_donor": self.gain_over_best_donor,
            "cost_delta_vs_cheapest_donor": self.cost_delta_vs_cheapest_donor,
            "dominated_by": list(self.dominated_by),
            "strictly_dominates_any": self.strictly_dominates_any,
            "reasons": list(self.reasons),
            "timestamp_et": self.timestamp_et,
        }


def _metrics_problem(m: Any, label: str) -> Optional[str]:
    if not isinstance(m, DonorMetrics):
        return f"{label} is not DonorMetrics"
    for name in ("score", "cost_usd", "latency_ms"):
        v = getattr(m, name)
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            return f"{label}.{name} is not a real number"
        if not math.isfinite(float(v)):
            return f"{label}.{name} is NaN/Inf"
    if m.cost_usd < 0:
        return f"{label}.cost_usd is negative"
    if m.latency_ms < 0:
        return f"{label}.latency_ms is negative"
    return None


def _rejected_invalid(reason: str) -> FusionGainDecision:
    return FusionGainDecision(
        accepted=False, is_super_additive=False, is_strict_pareto=False, valid_inputs=False,
        best_donor_id=None, best_donor_score=None, gain_over_best_donor=None,
        cost_delta_vs_cheapest_donor=None, dominated_by=(), strictly_dominates_any=False,
        reasons=(f"invalid input: {reason}",), timestamp_et=_now_et(),
    )


def validate_fusion_gain(
    fused: DonorMetrics,
    donors: Sequence[DonorMetrics],
    min_super_additive_gain: float = 1e-6,
    min_pareto_score_ratio: float = 0.95,
) -> FusionGainDecision:
    """Accept a fusion only if it is super-additive (beats the best donor by more
    than ``min_super_additive_gain``) or strictly Pareto-better on (score, cost)
    without sacrificing quality (>= ``min_pareto_score_ratio`` of the best donor).

    Fail-closed: empty donors or NaN/Inf/negative metrics yield ``accepted=False``.
    """
    gain_thr = _real("min_super_additive_gain", min_super_additive_gain)
    ratio = _real("min_pareto_score_ratio", min_pareto_score_ratio)
    if gain_thr < 0:
        raise ValueError("min_super_additive_gain must be >= 0")
    if ratio < 0:
        raise ValueError("min_pareto_score_ratio must be >= 0")
    donors = list(donors) if donors is not None else []
    if not donors:
        return _rejected_invalid("no donors")
    problem = _metrics_problem(fused, "fused")
    for i, d in enumerate(donors):
        problem = problem or _metrics_problem(d, f"donors[{i}]")
    if problem:
        return _rejected_invalid(problem)

    best = max(donors, key=lambda d: (d.score, -d.cost_usd))
    best_score = max(d.score for d in donors)
    cheapest = min(d.cost_usd for d in donors)
    is_super = fused.score > best_score + gain_thr
    dominated_by = tuple(
        d.donor_id
        for d in donors
        if d.score >= fused.score
        and d.cost_usd <= fused.cost_usd
        and (d.score > fused.score or d.cost_usd < fused.cost_usd)
    )
    dominates_any = any(
        fused.score >= d.score
        and fused.cost_usd <= d.cost_usd
        and (fused.score > d.score or fused.cost_usd < d.cost_usd)
        for d in donors
    )
    is_pareto = (
        len(dominated_by) == 0
        and fused.score >= ratio * best_score
        and (dominates_any or fused.cost_usd < cheapest)
    )
    accepted = is_super or is_pareto
    reasons: list[str] = []
    if is_super:
        reasons.append(
            f"super-additive: fused {fused.score:.6g} > best donor {best_score:.6g} + {gain_thr:g}"
        )
    else:
        reasons.append(f"not super-additive: fused {fused.score:.6g} vs best donor {best_score:.6g}")
    if is_pareto:
        reasons.append("strict Pareto: undominated and retains score ratio")
    else:
        if dominated_by:
            reasons.append(f"dominated by donors {list(dominated_by)}")
        if fused.score < ratio * best_score:
            reasons.append(
                f"score {fused.score:.6g} below {ratio:g} x best donor {best_score:.6g}"
            )
        if not dominates_any and not fused.cost_usd < cheapest:
            reasons.append("neither dominates a donor nor undercuts the cheapest donor")
    reasons.append("ACCEPTED" if accepted else "REJECTED")
    decision = FusionGainDecision(
        accepted=accepted,
        is_super_additive=is_super,
        is_strict_pareto=is_pareto,
        valid_inputs=True,
        best_donor_id=best.donor_id,
        best_donor_score=best_score,
        gain_over_best_donor=fused.score - best_score,
        cost_delta_vs_cheapest_donor=fused.cost_usd - cheapest,
        dominated_by=dominated_by,
        strictly_dominates_any=dominates_any,
        reasons=tuple(reasons),
        timestamp_et=_now_et(),
    )
    _emit("cere/fusion.gain_gate", decision.to_dict())
    return decision


# --------------------------------------------------------------------------- #
# Unified fusion entry point
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class FusionResult:
    mode: FusionMode
    payload: Mapping[str, Any]
    donor_ids: tuple[str, ...]
    gain_decision: Optional[FusionGainDecision]
    accepted: Optional[bool]  # None = no metrics supplied, gain gate not evaluated
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        def conv(x: Any) -> Any:
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, Mapping):
                return {str(k): conv(v) for k, v in x.items()}
            if isinstance(x, (list, tuple, set, frozenset)):
                return [conv(v) for v in (sorted(x) if isinstance(x, (set, frozenset)) else x)]
            if isinstance(x, (np.floating, np.integer)):
                return x.item()
            return x

        return {
            "subsystem": SUBSYSTEM_ID,
            "mode": self.mode.value,
            "payload": conv(self.payload),
            "donor_ids": list(self.donor_ids),
            "gain_decision": None if self.gain_decision is None else self.gain_decision.to_dict(),
            "accepted": self.accepted,
            "timestamp_et": self.timestamp_et,
        }


def _donor_ids(donors: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    ids = []
    for i, d in enumerate(donors):
        if not isinstance(d, Mapping):
            raise ValueError(f"donors[{i}] must be a mapping")
        did = d.get("id", d.get("donor_id"))
        if not isinstance(did, str) or not did:
            raise ValueError(f"donors[{i}] needs a non-empty string 'id'")
        ids.append(did)
    if len(set(ids)) != len(ids):
        raise ValueError("donor ids must be unique")
    return tuple(ids)


def _need(d: Mapping[str, Any], key: str, mode: FusionMode, did: str) -> Any:
    if key not in d:
        raise ValueError(f"{mode.value} fusion: donor '{did}' missing required key '{key}'")
    return d[key]


def _fuse_strategy(donors, ids, w, opts):
    # Per-task routing: each task is delegated to the donor strategy that scores best on it.
    tasks: set[str] = set()
    for d, i in zip(donors, ids):
        ts = _need(d, "task_scores", FusionMode.STRATEGY, i)
        tasks |= set(ts)
    if not tasks:
        raise ValueError("strategy fusion: no tasks")
    routing: dict[str, str] = {}
    fused_scores: dict[str, float] = {}
    for t in sorted(tasks):
        best_id, best = None, -math.inf
        for d, i in zip(donors, ids):
            s = d["task_scores"].get(t)
            if s is None:
                continue
            s = _real(f"{i}.task_scores[{t}]", s)
            if s > best:
                best_id, best = i, s
        if best_id is None:
            raise ValueError(f"strategy fusion: no donor provides a finite score for task '{t}'")
        routing[t] = best_id
        fused_scores[t] = best
    return {
        "routing": routing,
        "task_scores": fused_scores,
        "score": float(np.mean(list(fused_scores.values()))),
    }


def _fuse_feature(donors, ids, w, opts):
    # Union of named feature vectors; features shared by several donors are weight-averaged.
    acc: dict[str, list[tuple[float, np.ndarray, str]]] = {}
    for d, i, wi in zip(donors, ids, w):
        feats = _need(d, "features", FusionMode.FEATURE, i)
        for name, vec in feats.items():
            a = np.asarray(vec, dtype=np.float64)
            if not np.all(np.isfinite(a)):
                raise ValueError(f"feature '{name}' of donor '{i}' contains NaN/Inf")
            acc.setdefault(name, []).append((wi, a, i))
    if not acc:
        raise ValueError("feature fusion: no features")
    fused: dict[str, np.ndarray] = {}
    provenance: dict[str, list[str]] = {}
    for name in sorted(acc):
        shapes = {a.shape for _, a, _ in acc[name]}
        if len(shapes) != 1:
            raise ValueError(f"feature '{name}' has inconsistent shapes {sorted(shapes)}")
        ws = np.array([x[0] for x in acc[name]])
        fused[name] = np.tensordot(ws / ws.sum(), np.stack([x[1] for x in acc[name]]), axes=1)
        provenance[name] = [x[2] for x in acc[name]]
    return {"features": fused, "provenance": provenance, "n_features": len(fused)}


def _fuse_neural(donors, ids, w, opts):
    deltas = [_need(d, "delta", FusionMode.NEURAL, i) for d, i in zip(donors, ids)]
    method = opts.get("method", "ties")
    if method == "ties":
        r = ties_merge(deltas, density=opts.get("density", 0.2), weights=w,
                       rescale=opts.get("rescale", False))
        return {"method": "ties", "merged_delta": r.merged_delta,
                "elected_sign": r.elected_sign,
                "agreeing_donor_counts": r.agreeing_donor_counts}
    if method == "dare":
        r2 = dare_merge(deltas, drop_rate=opts.get("drop_rate", 0.5), weights=w,
                        seed=opts.get("seed", 42), use_ties=opts.get("use_ties", False),
                        ties_density=opts.get("ties_density", 1.0))
        return {"method": "dare", "merged_delta": r2.merged_delta}
    raise ValueError(f"unknown neural merge method '{method}' (use 'ties' or 'dare')")


def _fuse_mathematical(donors, ids, w, opts):
    # Donors expose polynomial coefficients (lowest degree first); fused = weighted blend.
    polys = []
    for d, i in zip(donors, ids):
        c = np.asarray(_need(d, "coefficients", FusionMode.MATHEMATICAL, i), dtype=np.float64)
        if c.ndim != 1 or c.size == 0 or not np.all(np.isfinite(c)):
            raise ValueError(f"donor '{i}' coefficients must be a finite non-empty 1-D array")
        polys.append(c)
    deg = max(p.size for p in polys)
    padded = np.stack([np.pad(p, (0, deg - p.size)) for p in polys])
    coeff = np.tensordot(w / w.sum(), padded, axes=1)
    out: dict[str, Any] = {"coefficients": coeff, "degree": deg - 1}
    if "eval_points" in opts:
        x = np.asarray(opts["eval_points"], dtype=np.float64)
        out["values"] = np.polynomial.polynomial.polyval(x, coeff)
    return out


def _fuse_expert(donors, ids, w, opts):
    # MoE-style: per domain, route to the expert with the highest gate score.
    gates: dict[str, tuple[float, str]] = {}
    for d, i in zip(donors, ids):
        g = _need(d, "domain_scores", FusionMode.EXPERT, i)
        for dom, s in g.items():
            s = _real(f"{i}.domain_scores[{dom}]", s)
            if dom not in gates or s > gates[dom][0]:
                gates[dom] = (s, i)
    if not gates:
        raise ValueError("expert fusion: no domains")
    table = {dom: gates[dom][1] for dom in sorted(gates)}
    experts_used = sorted(set(table.values()))
    return {
        "routing_table": table,
        "domain_scores": {k: gates[k][0] for k in sorted(gates)},
        "experts_used": experts_used,
        "score": float(np.mean([gates[k][0] for k in gates])),
    }


def _fuse_knowledge(donors, ids, w, opts):
    # Union of (value, confidence) facts; conflicts resolved by max weighted confidence.
    best: dict[str, tuple[float, Any, str]] = {}
    conflicts: dict[str, list[str]] = {}
    for d, i, wi in zip(donors, ids, w):
        facts = _need(d, "facts", FusionMode.KNOWLEDGE, i)
        for key, (val, conf) in facts.items():
            c = _real(f"{i}.facts[{key}].confidence", conf) * wi
            if key in best and best[key][1] != val:
                conflicts.setdefault(key, [best[key][2]]).append(i)
            if key not in best or c > best[key][0]:
                best[key] = (c, val, i)
    if not best:
        raise ValueError("knowledge fusion: no facts")
    return {
        "facts": {k: best[k][1] for k in sorted(best)},
        "source": {k: best[k][2] for k in sorted(best)},
        "conflicts": {k: sorted(set(v)) for k, v in sorted(conflicts.items())},
        "n_facts": len(best),
    }


def _fuse_distillation(donors, ids, w, opts):
    # Soft-target ensemble: weighted mean of temperature-softmaxed teacher logits.
    temp = _real("temperature", opts.get("temperature", 2.0))
    if temp <= 0:
        raise ValueError("temperature must be > 0")
    probs = []
    for d, i in zip(donors, ids):
        z = np.asarray(_need(d, "logits", FusionMode.DISTILLATION, i), dtype=np.float64)
        if z.ndim != 2 or z.size == 0 or not np.all(np.isfinite(z)):
            raise ValueError(f"donor '{i}' logits must be a finite non-empty 2-D array")
        z = z / temp
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        probs.append(e / e.sum(axis=1, keepdims=True))
    if len({p.shape for p in probs}) != 1:
        raise ValueError("teacher logits must share one shape")
    soft = np.tensordot(w / w.sum(), np.stack(probs), axes=1)
    return {"soft_targets": soft, "hard_labels": np.argmax(soft, axis=1),
            "temperature": temp}


def _fuse_runtime(donors, ids, w, opts):
    # Cost-ordered cascade: cheapest donor first, escalate on rejection.
    rows = []
    for d, i in zip(donors, ids):
        cost = _real(f"{i}.cost_usd", _need(d, "cost_usd", FusionMode.RUNTIME, i))
        acc = _real(f"{i}.accept_rate", d.get("accept_rate", 1.0))
        if cost < 0 or not 0.0 <= acc <= 1.0:
            raise ValueError(f"donor '{i}': cost_usd >= 0 and accept_rate in [0,1] required")
        rows.append((cost, i, acc))
    rows.sort()
    chain = [r[1] for r in rows]
    # expected cost: donor k is invoked iff every earlier donor rejected
    reach, exp_cost = 1.0, 0.0
    for cost, _, acc in rows:
        exp_cost += reach * cost
        reach *= 1.0 - acc
    return {"cascade": chain, "expected_cost_usd": exp_cost, "fallthrough_probability": reach}


_DISPATCH = {
    FusionMode.STRATEGY: _fuse_strategy,
    FusionMode.FEATURE: _fuse_feature,
    FusionMode.NEURAL: _fuse_neural,
    FusionMode.MATHEMATICAL: _fuse_mathematical,
    FusionMode.EXPERT: _fuse_expert,
    FusionMode.KNOWLEDGE: _fuse_knowledge,
    FusionMode.DISTILLATION: _fuse_distillation,
    FusionMode.RUNTIME: _fuse_runtime,
}


def fuse_capabilities(
    mode: FusionMode,
    donors: Sequence[Mapping[str, Any]],
    *,
    weights: Optional[Sequence[float]] = None,
    fused_metrics: Optional[DonorMetrics] = None,
    donor_metrics: Optional[Sequence[DonorMetrics]] = None,
    min_super_additive_gain: float = 1e-6,
    min_pareto_score_ratio: float = 0.95,
    **options: Any,
) -> FusionResult:
    """Fuse donor capabilities under ``mode``; gate with ``validate_fusion_gain``
    when ``fused_metrics`` and ``donor_metrics`` are supplied.

    Donor dicts need an ``id`` plus mode-specific keys:
      strategy ``task_scores``; feature ``features``; neural ``delta``;
      mathematical ``coefficients``; expert ``domain_scores``; knowledge ``facts``
      ({key: (value, confidence)}); distillation ``logits``; runtime ``cost_usd``
      (+ optional ``accept_rate``).
    """
    mode = FusionMode(mode)
    donors = list(donors) if donors is not None else []
    if not donors:
        raise ValueError("donors must be non-empty")
    ids = _donor_ids(donors)
    w = _validate_weights(weights, len(donors))
    payload = _DISPATCH[mode](donors, ids, w, options)

    decision: Optional[FusionGainDecision] = None
    if (fused_metrics is None) != (donor_metrics is None):
        raise ValueError("provide both fused_metrics and donor_metrics, or neither")
    if fused_metrics is not None:
        decision = validate_fusion_gain(
            fused_metrics, donor_metrics, min_super_additive_gain, min_pareto_score_ratio
        )
    res = FusionResult(
        mode=mode,
        payload=payload,
        donor_ids=ids,
        gain_decision=decision,
        accepted=None if decision is None else decision.accepted,
        timestamp_et=_now_et(),
    )
    _emit("cere/fusion.fuse", {"subsystem": SUBSYSTEM_ID, "mode": mode.value,
                               "donor_ids": list(ids), "accepted": res.accepted,
                               "timestamp_et": res.timestamp_et})
    return res


__all__ = [
    "DareMergeResult",
    "DonorMetrics",
    "FusionGainDecision",
    "FusionMode",
    "FusionResult",
    "TiesMergeResult",
    "dare_merge",
    "fuse_capabilities",
    "ties_merge",
    "validate_fusion_gain",
]
