"""CERE #31 ``cere/attribution`` — Intelligence Attribution.

Fail-closed attribution of a capability gain to its causes (the extracted
expert vs. confounders such as extra compute, prompt engineering, an external
verifier, data overlap or a routing change).  With a full factorial of
ablations, exact Shapley values (efficiency: ``sum(phi) == v(N) - v(empty)``)
and Shapley 2-way interaction indices are computed; any missing control makes
``attribution_verified`` False.

Pure stdlib.  Timestamps are US Eastern Time.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from datetime import datetime
from math import factorial
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

try:  # lazy / optional: spine may be merged in parallel
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover - depends on tree state
    _spine = None

ET = ZoneInfo("America/New_York")

CANONICAL_CONFOUNDERS = (
    "extracted_expert",
    "extra_compute_tokens",
    "prompt_engineering",
    "external_verifier",
    "data_overlap",
    "routing_change",
)
PRIMARY_FACTOR = "extracted_expert"
MAX_EXACT_FACTORS = 12
_EPS = 1e-12


def now_et_iso() -> str:
    """Current time as an Eastern-Time ISO-8601 string (never UTC / ``Z``)."""
    return datetime.now(ET).isoformat()


@dataclass
class FactorAttribution:
    factor: str
    shapley_value: float
    leave_one_out_marginal: float | None
    solo_marginal: float | None
    attribution_share: float
    is_confounder: bool


@dataclass
class AttributionReport:
    target_capability: str
    baseline_score: float | None
    full_score: float | None
    total_gain: float
    present_factors: list[str]
    attributions: dict[str, FactorAttribution]
    shapley_values: dict[str, float]
    pairwise_interactions: dict[str, float]
    shapley_sum: float
    shapley_sum_error: float
    attribution_verified: bool
    missing_controls: list[str]
    blocking_reasons: list[str]
    confounder_warnings: list[str]
    attributed_at_et: str = field(default_factory=now_et_iso)


def format_subset(subset: Iterable[str], order: Sequence[str] | None = None) -> str:
    """Deterministic label: ``baseline()`` for empty, else ``subset(a,b)``."""
    items = list(subset)
    if not items:
        return "baseline()"
    if order is not None:
        rank = {f: i for i, f in enumerate(order)}
        items.sort(key=lambda f: (rank.get(f, len(rank)), f))
    else:
        items.sort()
    return "subset(" + ",".join(items) + ")"


def interaction_key(a: str, b: str) -> str:
    return f"{a}&{b}"


def normalize_ablation_key(key: Any) -> frozenset[str]:
    """frozenset / set / tuple / list / comma-separated string / ``""`` -> frozenset."""
    if isinstance(key, frozenset):
        items: Iterable[Any] = key
    elif isinstance(key, str):
        items = [t for t in (s.strip() for s in key.split(",")) if t]
    elif isinstance(key, (set, tuple, list)):
        items = key
    else:
        raise TypeError(f"unsupported ablation key type: {type(key).__name__}")
    out = []
    for it in items:
        if not isinstance(it, str) or not it.strip():
            raise ValueError(f"ablation key member must be a non-empty string, got {it!r}")
        out.append(it.strip())
    return frozenset(out)


def _normalize_scores(raw: Mapping[Any, float]) -> dict[frozenset[str], float]:
    out: dict[frozenset[str], float] = {}
    for k, v in raw.items():
        nk = normalize_ablation_key(k)
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"ablation score for {sorted(nk)} must be finite")
        if nk in out and abs(out[nk] - fv) > 1e-12:
            raise ValueError(f"conflicting ablation scores for {format_subset(nk)}")
        out[nk] = fv
    return out


def exact_shapley(
    factors: Sequence[str], value: Mapping[frozenset[str], float]
) -> dict[str, float]:
    """Exact Shapley values from a complete characteristic function ``value``."""
    n = len(factors)
    phi: dict[str, float] = {}
    nfact = factorial(n)
    for i in factors:
        others = [f for f in factors if f != i]
        total = 0.0
        for r in range(len(others) + 1):
            w = factorial(r) * factorial(n - r - 1) / nfact
            for s in itertools.combinations(others, r):
                fs = frozenset(s)
                total += w * (value[fs | {i}] - value[fs])
        phi[i] = total
    return phi


def shapley_interactions(
    factors: Sequence[str], value: Mapping[frozenset[str], float]
) -> dict[str, float]:
    """Shapley 2-way interaction index ``I_ij`` (positive = synergy)."""
    n = len(factors)
    out: dict[str, float] = {}
    if n < 2:
        return out
    denom = factorial(n - 1)
    for i, j in itertools.combinations(factors, 2):
        others = [f for f in factors if f not in (i, j)]
        total = 0.0
        for r in range(len(others) + 1):
            w = factorial(r) * factorial(n - r - 2) / denom
            for s in itertools.combinations(others, r):
                fs = frozenset(s)
                total += w * (value[fs | {i, j}] - value[fs | {i}] - value[fs | {j}] + value[fs])
        out[interaction_key(i, j)] = total
    return out


def attribute_capability_gain(
    present_factors: Sequence[str],
    ablation_scores: Mapping[Any, float],
    required_controls: Sequence[str] | None = None,
    target_capability: str = "default",
    require_full_factorial: bool = True,
    confounder_dominance_threshold: float = 0.5,
) -> AttributionReport:
    """Attribute ``score(full) - score(baseline)`` to ``present_factors``.

    ``ablation_scores`` maps the *set of active factors* of a run to its score.
    ``required_controls`` (default: all present factors) must each have control
    arms: with ``require_full_factorial`` every subset of ``present_factors``
    must exist; otherwise baseline, full, and per-factor leave-one-out and solo
    arms.  Anything missing -> ``attribution_verified=False`` plus explicit
    ``missing_controls`` / ``blocking_reasons`` (fail-closed).
    """
    if isinstance(present_factors, str):
        raise TypeError("present_factors must be a sequence of strings, not a string")
    factors: list[str] = []
    for f in present_factors:
        if not isinstance(f, str) or not f.strip():
            raise ValueError(f"factors must be non-empty strings, got {f!r}")
        f = f.strip()
        if f in factors:
            raise ValueError(f"duplicate factor: {f}")
        factors.append(f)
    controls = list(factors) if required_controls is None else []
    if required_controls is not None:
        for f in required_controls:
            if not isinstance(f, str) or not f.strip():
                raise ValueError(f"required_controls must be non-empty strings, got {f!r}")
            if f.strip() not in controls:
                controls.append(f.strip())
    if not (math.isfinite(confounder_dominance_threshold) and 0.0 < confounder_dominance_threshold <= 1.0):
        raise ValueError("confounder_dominance_threshold must be in (0, 1]")

    scores = _normalize_scores(ablation_scores)
    fset = frozenset(factors)
    n = len(factors)
    missing: list[str] = []
    blocking: list[str] = []
    warnings: list[str] = []

    stray = sorted({x for k in scores for x in k if x not in fset})
    if stray:
        warnings.append(f"ablation_scores mention factors outside present_factors (ignored): {stray}")
    scores = {k: v for k, v in scores.items() if k <= fset}

    if n == 0:
        blocking.append("present_factors is empty: nothing to attribute")
    for c in controls:
        if c not in fset:
            missing.append(f"control({c})")
            blocking.append(f"required control {c!r} is not among present_factors: no control arm can explain it")

    baseline_present = frozenset() in scores
    full_present = fset in scores
    if not baseline_present:
        missing.append(format_subset([]))
        blocking.append("baseline ablation (no factors active) is missing")
    if n and not full_present:
        missing.append(format_subset(factors, factors))
        blocking.append("full-treatment ablation (all factors active) is missing")

    if require_full_factorial:
        for r in range(1, n + 1):
            for s in itertools.combinations(factors, r):
                if frozenset(s) not in scores and not (r == n and not full_present):
                    missing.append(format_subset(s, factors))
        n_missing_sub = len([m for m in missing if m.startswith("subset(")])
        if n_missing_sub:
            blocking.append(f"full factorial incomplete: {n_missing_sub} subset ablation(s) missing")
        if n > MAX_EXACT_FACTORS:
            blocking.append(f"exact Shapley supports at most {MAX_EXACT_FACTORS} factors, got {n}")
    else:
        for f in controls:
            if f not in fset:
                continue
            loo = fset - {f}
            if loo not in scores and loo != frozenset():
                missing.append(f"leave_one_out({f})")
            elif loo == frozenset() and not baseline_present:
                pass  # already reported as baseline()
            if frozenset({f}) not in scores and frozenset({f}) != fset:
                missing.append(f"solo({f})")
        if any(m.startswith(("leave_one_out", "solo")) for m in missing):
            blocking.append("required leave-one-out / solo control ablations are missing")

    # preserve first-seen order, drop duplicates
    missing = list(dict.fromkeys(missing))

    baseline_score = scores.get(frozenset())
    full_score = scores.get(fset) if n else None
    total_gain = (full_score - baseline_score) if (baseline_score is not None and full_score is not None) else 0.0

    verified = not blocking and not missing
    shap: dict[str, float] = {}
    inter: dict[str, float] = {}
    loo_m: dict[str, float | None] = {f: None for f in factors}
    solo_m: dict[str, float | None] = {f: None for f in factors}
    if baseline_score is not None and full_score is not None:
        for f in factors:
            if (fset - {f}) in scores:
                loo_m[f] = full_score - scores[fset - {f}]
            if frozenset({f}) in scores:
                solo_m[f] = scores[frozenset({f})] - baseline_score

    if verified and require_full_factorial:
        shap = exact_shapley(factors, scores)
        inter = shapley_interactions(factors, scores)
    elif verified:
        raw = {}
        for f in factors:
            parts = [x for x in (loo_m[f], solo_m[f]) if x is not None]
            raw[f] = sum(parts) / len(parts) if parts else 0.0
        denom = sum(raw.values())
        if abs(denom) > _EPS:
            shap = {f: raw[f] / denom * total_gain for f in factors}
        else:
            shap = {f: total_gain / n for f in factors}
        warnings.append(
            "partial-factorial attribution: normalized leave-one-out/solo marginals "
            "(approximate; pairwise interactions not estimated)"
        )

    s_sum = float(sum(shap.values())) if shap else 0.0
    s_err = abs(s_sum - total_gain) if shap else 0.0
    if verified and shap and s_err > 1e-9:
        verified = False
        blocking.append(f"Shapley efficiency violated: |sum(phi) - gain| = {s_err:.3e}")

    attributions: dict[str, FactorAttribution] = {}
    for f, phi in shap.items():
        share = phi / total_gain if abs(total_gain) > _EPS else 0.0
        attributions[f] = FactorAttribution(
            factor=f, shapley_value=float(phi), leave_one_out_marginal=loo_m[f],
            solo_marginal=solo_m[f], attribution_share=float(share),
            is_confounder=(f != PRIMARY_FACTOR),
        )

    if shap and total_gain > _EPS:
        conf = {f: v for f, v in shap.items() if f != PRIMARY_FACTOR}
        conf_share = sum(conf.values()) / total_gain
        if conf and conf_share >= confounder_dominance_threshold:
            top = sorted(conf, key=lambda f: (-conf[f], f))
            warnings.append(
                f"confounders account for {conf_share:.1%} of the total gain "
                f"(>= {confounder_dominance_threshold:.0%}); dominant: {top[0]}"
                + (f" ({conf[top[0]] / total_gain:.1%})" if total_gain else "")
            )
        if PRIMARY_FACTOR not in shap:
            warnings.append(f"{PRIMARY_FACTOR!r} is not among present_factors: gain cannot be credited to the expert")

    return AttributionReport(
        target_capability=target_capability, baseline_score=baseline_score, full_score=full_score,
        total_gain=float(total_gain), present_factors=factors, attributions=attributions,
        shapley_values={f: float(v) for f, v in shap.items()}, pairwise_interactions=inter,
        shapley_sum=s_sum, shapley_sum_error=float(s_err), attribution_verified=bool(verified),
        missing_controls=missing, blocking_reasons=blocking, confounder_warnings=warnings,
    )
