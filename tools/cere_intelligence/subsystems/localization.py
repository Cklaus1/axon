"""CERE #18 ``cere/localization`` — Intelligence Localization.

A multi-granularity map of *where* a capability lives (model -> parameter) and
a sparse-intervention analyser that measures cross-layer nonlinear synergy and
strictly qualifies containment claims: sparse causal importance does **not**
imply standalone containment.

Pure stdlib.  Timestamps are US Eastern Time.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

try:  # lazy / optional: spine may be merged in parallel
    from tools.cere_intelligence.subsystems import spine as _spine
except ImportError:  # pragma: no cover - depends on tree state
    _spine = None

ET = ZoneInfo("America/New_York")


def now_et_iso() -> str:
    """Current time as an Eastern-Time ISO-8601 string (never UTC / ``Z``)."""
    return datetime.now(ET).isoformat()


class LocalizationGranularity(str, Enum):
    MODEL = "model"
    LAYER = "layer"
    EXPERT = "expert"
    ATTENTION_HEAD = "attention_head"
    NEURON = "neuron"
    FEATURE = "feature"
    SUBSPACE = "subspace"
    CIRCUIT = "circuit"
    PARAMETER = "parameter"


_GRAN_ORDER = list(LocalizationGranularity)

CONTAINMENT_CAVEAT = (
    "Sparse causal activation / top-k importance does NOT imply standalone containment: "
    "the capability may still rely on distributed background representations or on "
    "cross-layer nonlinear synergy outside the selected units."
)


@dataclass
class LocalizedUnit:
    unit_id: str
    granularity: LocalizationGranularity
    causal_importance: float
    layer_index: int | None = None
    activation_frequency: float | None = None
    coordinates: dict[str, Any] = field(default_factory=dict)
    standalone_sufficient: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.granularity = LocalizationGranularity(self.granularity)
        if not isinstance(self.unit_id, str) or not self.unit_id:
            raise ValueError("unit_id must be a non-empty string")
        if not math.isfinite(float(self.causal_importance)):
            raise ValueError("causal_importance must be finite")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["granularity"] = self.granularity.value
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LocalizedUnit":
        return cls(
            unit_id=d["unit_id"], granularity=LocalizationGranularity(d["granularity"]),
            causal_importance=float(d["causal_importance"]), layer_index=d.get("layer_index"),
            activation_frequency=d.get("activation_frequency"),
            coordinates=dict(d.get("coordinates", {})),
            standalone_sufficient=bool(d.get("standalone_sufficient", False)),
            metadata=dict(d.get("metadata", {})),
        )


@dataclass
class LocalizationMap:
    capability: str
    model_id: str
    units: list[LocalizedUnit]
    created_at_et: str = field(default_factory=now_et_iso)

    def granularities_present(self) -> list[LocalizationGranularity]:
        present = {u.granularity for u in self.units}
        return [g for g in _GRAN_ORDER if g in present]

    def by_granularity(self, granularity: LocalizationGranularity | str) -> list[LocalizedUnit]:
        g = LocalizationGranularity(granularity)
        return [u for u in self.units if u.granularity == g]

    def top_k(self, k: int, granularity: LocalizationGranularity | str | None = None) -> list[LocalizedUnit]:
        if k < 0:
            raise ValueError("k must be >= 0")
        pool = self.units if granularity is None else self.by_granularity(granularity)
        return sorted(pool, key=lambda u: (-abs(u.causal_importance), u.unit_id))[:k]

    def granularity_summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for g in self.granularities_present():
            us = self.by_granularity(g)
            imps = [abs(u.causal_importance) for u in us]
            best = max(us, key=lambda u: (abs(u.causal_importance), u.unit_id))
            out[g.value] = {
                "count": len(us),
                "total_importance": float(sum(imps)),
                "mean_importance": float(sum(imps) / len(imps)),
                "max_importance": float(max(imps)),
                "top_unit_id": best.unit_id,
                "n_standalone_sufficient": sum(1 for u in us if u.standalone_sufficient),
            }
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability, "model_id": self.model_id,
            "units": [u.to_dict() for u in self.units], "created_at_et": self.created_at_et,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LocalizationMap":
        return cls(
            capability=d["capability"], model_id=d["model_id"],
            units=[LocalizedUnit.from_dict(u) for u in d.get("units", [])],
            created_at_et=d.get("created_at_et", now_et_iso()),
        )


@dataclass
class SynergyPair:
    unit_a: str
    unit_b: str
    layer_a: int
    layer_b: int
    effect_a: float
    effect_b: float
    effect_ab: float
    synergy: float
    interaction_type: str


@dataclass
class SparseInterventionReport:
    total_units: int
    selected_unit_ids: list[str]
    sparsity_fraction: float
    selection_mode: str
    unit_importance_scores: dict[str, float]
    synergy_pairs: list[SynergyPair]
    max_abs_cross_layer_synergy: float
    has_nonlinear_cross_layer_synergy: bool
    standalone_containment_verified: bool
    standalone_score: float | None
    containment_qualification: str
    warnings: list[str]
    analyzed_at_et: str = field(default_factory=now_et_iso)


def analyze_sparse_intervention(
    units: Sequence[LocalizedUnit | str],
    unit_effects: Mapping[str, float],
    joint_effects: Mapping[tuple[str, str], float] | None = None,
    top_k: int | None = None,
    top_fraction: float | None = None,
    synergy_tolerance: float = 1e-4,
    standalone_eval_fn: Callable[[list[str]], float] | None = None,
    standalone_threshold: float = 0.9,
    include_same_layer: bool = False,
) -> SparseInterventionReport:
    """Select the sparsest important units and probe their interactions.

    ``units`` are :class:`LocalizedUnit` (layer taken from ``layer_index``) or
    bare ids.  ``unit_effects[id]`` is the single-unit causal effect and
    ``joint_effects[(a, b)]`` the measured effect of intervening on both.
    Exactly one of ``top_k`` / ``top_fraction`` must be given;
    ``top_fraction`` selects ``max(1, ceil(total * fraction))`` units.

    ``standalone_containment_verified`` is True *only* when
    ``standalone_eval_fn(selected_ids) >= standalone_threshold``.
    """
    unit_list = list(units)
    total = len(unit_list)
    if total == 0:
        raise ValueError("units must be non-empty")
    if (top_k is None) == (top_fraction is None):
        raise ValueError("specify exactly one of top_k or top_fraction")
    if not (math.isfinite(synergy_tolerance) and synergy_tolerance >= 0):
        raise ValueError("synergy_tolerance must be finite and >= 0")
    ids: list[str] = []
    layers: dict[str, int | None] = {}
    for u in unit_list:
        uid = u.unit_id if isinstance(u, LocalizedUnit) else str(u)
        if not uid:
            raise ValueError("unit ids must be non-empty")
        if uid in layers:
            raise ValueError(f"duplicate unit id: {uid}")
        ids.append(uid)
        layers[uid] = u.layer_index if isinstance(u, LocalizedUnit) else None
    missing = [i for i in ids if i not in unit_effects]
    if missing:
        raise ValueError(f"unit_effects missing for {len(missing)} unit(s), e.g. {missing[:3]}")
    for i in ids:
        if not math.isfinite(float(unit_effects[i])):
            raise ValueError(f"unit_effects[{i!r}] must be finite")

    for jkey, jval in (joint_effects or {}).items():
        if not math.isfinite(float(jval)):
            raise ValueError(f"joint_effects[{jkey!r}] must be finite")

    warnings: list[str] = []
    if top_k is not None:
        if isinstance(top_k, bool):
            raise ValueError("top_k must be an integer >= 1, not a bool")
        if int(top_k) != top_k or top_k < 1:
            raise ValueError("top_k must be an integer >= 1")
        n_sel = min(int(top_k), total)
        mode = f"top_k={int(top_k)}"
        if top_k > total:
            warnings.append(f"top_k={top_k} exceeds total_units={total}; clamped")
    else:
        assert top_fraction is not None
        if not (math.isfinite(top_fraction) and 0.0 < top_fraction <= 1.0):
            raise ValueError("top_fraction must be in (0, 1]")
        # tiny epsilon guards float noise such as 20000 * 0.0001 = 2.0000000000000004
        n_sel = min(total, max(1, math.ceil(total * top_fraction - 1e-9)))
        mode = f"top_fraction={top_fraction:g}"

    ranked = sorted(ids, key=lambda i: (-abs(float(unit_effects[i])), i))
    selected = ranked[:n_sel]
    scores = {i: float(unit_effects[i]) for i in selected}

    pairs: list[SynergyPair] = []
    max_cross = 0.0
    for key, e_ab in (joint_effects or {}).items():
        a, b = key
        if a not in layers or b not in layers:
            warnings.append(f"joint effect for unknown unit pair ({a}, {b}) ignored")
            continue
        la, lb = layers[a], layers[b]
        if la is None or lb is None:
            warnings.append(f"joint effect ({a}, {b}) skipped: layer_index unknown")
            continue
        cross = la != lb
        if not cross and not include_same_layer:
            continue
        ea, eb = float(unit_effects[a]), float(unit_effects[b])
        eab = float(e_ab)
        syn = eab - ea - eb
        itype = "superadditive" if syn > synergy_tolerance else (
            "redundant" if syn < -synergy_tolerance else "additive")
        pairs.append(SynergyPair(a, b, la, lb, ea, eb, eab, syn, itype))
        if cross:
            max_cross = max(max_cross, abs(syn))
    pairs.sort(key=lambda s: (-abs(s.synergy), s.unit_a, s.unit_b))
    nonlinear = any(
        p.layer_a != p.layer_b and p.interaction_type != "additive" for p in pairs
    )

    verified = False
    standalone_score: float | None = None
    qualification = CONTAINMENT_CAVEAT
    if standalone_eval_fn is None:
        qualification += " No standalone evaluation supplied: containment is UNVERIFIED."
    else:
        raw = float(standalone_eval_fn(list(selected)))
        if math.isfinite(raw):
            standalone_score = raw
            verified = raw >= standalone_threshold
        else:
            warnings.append("standalone_eval_fn returned a non-finite score; treated as failed")
        qualification += (
            f" Standalone evaluation score {standalone_score} "
            f"{'>=' if verified else '<'} threshold {standalone_threshold:g}: "
            f"containment {'verified' if verified else 'NOT verified'} for this selection only."
        )
    if nonlinear:
        warnings.append("nonlinear cross-layer synergy detected: units are not independently additive")

    return SparseInterventionReport(
        total_units=total, selected_unit_ids=selected, sparsity_fraction=len(selected) / total,
        selection_mode=mode, unit_importance_scores=scores, synergy_pairs=pairs,
        max_abs_cross_layer_synergy=float(max_cross), has_nonlinear_cross_layer_synergy=nonlinear,
        standalone_containment_verified=verified, standalone_score=standalone_score,
        containment_qualification=qualification, warnings=warnings,
    )
