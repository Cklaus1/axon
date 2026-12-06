"""Medicine lab: Bayesian diagnostics, 1-compartment decay, 2x2 cohort statistics, safety gates.

RESEARCH ONLY - NOT CLINICAL ADVICE.  Pure Python ``math`` / ``re`` + NumPy-free
deterministic maths; no scipy, no network, no live execution.  Every result is
stamped ``research_only_not_clinical_advice=True`` and cannot be built otherwise.
Timestamps are US Eastern Time.  Heavy storage lives on the UGREEN NAS.
"""

from __future__ import annotations

import copy
import math
import re
import types
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

try:  # real SDK (package import); falls back to minimal stubs when imported standalone
    from .domain_sdk import (
        DomainManifest,
        DomainPermissions,
        DomainRegistry,
        ValidationGateError,
        compute_digest,
        et_now_iso,
    )

    _SDK_AVAILABLE = True
except Exception:  # pragma: no cover - exercised by the standalone-import test
    import hashlib as _hashlib
    import json as _json
    from datetime import datetime as _datetime
    from zoneinfo import ZoneInfo as _ZoneInfo

    _SDK_AVAILABLE = False
    _FALLBACK_BLOCKED: tuple[str, ...] = (":18307", "127.0.0.1:18307", "localhost:18307", "cere-t4.service")

    class ValidationGateError(ValueError):  # type: ignore[no-redef]
        """A verification / evidence gate failed (fail-closed)."""

    def et_now_iso() -> str:  # type: ignore[no-redef]
        return _datetime.now(_ZoneInfo("America/New_York")).replace(microsecond=0).isoformat()

    def compute_digest(payload: Any) -> str:  # type: ignore[no-redef]
        text = _json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=True)
        return "sha256:" + _hashlib.sha256(text.encode("utf-8")).hexdigest()

    @dataclass(frozen=True)
    class DomainPermissions:  # type: ignore[no-redef]
        live_execution: bool = False
        external_network: bool = False
        prod_endpoint_access: bool = False
        allowed_environments: tuple[str, ...] = ("simulation", "research")
        blocked_endpoints: tuple[str, ...] = _FALLBACK_BLOCKED

    @dataclass
    class DomainManifest:  # type: ignore[no-redef]
        domain_id: str
        parent: str | None = None
        version: str = "0.1.0"
        ontology: dict[str, Any] = field(default_factory=lambda: {"concepts": [], "relations": []})
        shared_capabilities: list[str] = field(default_factory=list)
        specialist_capabilities: list[str] = field(default_factory=list)
        data_sources: list[dict[str, Any]] = field(default_factory=list)
        math_engines: list[str] = field(default_factory=list)
        simulators: list[str] = field(default_factory=list)
        verification_gates: list[str] = field(default_factory=list)
        permissions: DomainPermissions = field(default_factory=DomainPermissions)
        portability: dict[str, Any] = field(default_factory=lambda: {"cross_model": True})
        contribution_policy: dict[str, Any] = field(
            default_factory=lambda: {
                "allow_horizontal_publish": True,
                "require_independent_verification": True,
                "min_evidence_score": 0.85,
            }
        )
        storage_root: str = ""
        benchmarks: list[str] = field(default_factory=list)
        safety_boundaries: dict[str, Any] = field(
            default_factory=lambda: {
                "research_only": True,
                "blocked_endpoints": list(_FALLBACK_BLOCKED),
                "audit_required": True,
            }
        )
        created_at_et: str = field(default_factory=et_now_iso)

        def validate(self) -> "DomainManifest":
            if not self.domain_id or not self.storage_root:
                raise ValidationGateError("fallback manifest needs domain_id and storage_root")
            for hard in (":18307", "cere-t4.service"):
                if hard not in self.permissions.blocked_endpoints:
                    raise ValidationGateError(f"permissions.blocked_endpoints must include {hard!r}")
            if self.created_at_et.endswith("Z"):
                raise ValidationGateError("created_at_et must be Eastern Time (no 'Z')")
            return self

    @dataclass
    class _FallbackAsset:
        capability_id: str
        source_domain: str
        title: str
        summary: str
        asset_type: str
        verification_gate: str
        evidence: dict[str, Any]
        evidence_digest: str
        published_at_et: str

    class DomainRegistry:  # type: ignore[no-redef]
        """Minimal stand-in used only when ``domain_sdk`` cannot be imported."""

        def __init__(self) -> None:
            self._domains: dict[str, DomainManifest] = {}
            self._assets: dict[str, _FallbackAsset] = {}

        def register(self, manifest: DomainManifest, *, replace: bool = False) -> DomainManifest:
            manifest.validate()
            if manifest.domain_id in self._domains and not replace:
                raise ValidationGateError(f"domain {manifest.domain_id!r} already registered")
            if manifest.parent is not None and manifest.parent not in self._domains:
                raise ValidationGateError(f"parent {manifest.parent!r} is not registered")
            self._domains[manifest.domain_id] = manifest
            return manifest

        def get(self, domain_id: str) -> DomainManifest:
            return self._domains[domain_id]

        def __contains__(self, domain_id: object) -> bool:
            return domain_id in self._domains

        def publish_to_horizontal_library(
            self,
            source_domain: str,
            capability_id: str,
            title: str,
            summary: str,
            evidence: Mapping[str, Any],
            verification_gate: str,
            asset_type: str = "capability",
        ) -> _FallbackAsset:
            if source_domain not in self._domains:
                raise ValidationGateError(f"source domain {source_domain!r} is not registered")
            if verification_gate not in self._domains[source_domain].verification_gates:
                raise ValidationGateError(f"verification_gate {verification_gate!r} is not declared")
            if evidence.get("verified") is not True:
                raise ValidationGateError("evidence is not verified")
            ev = dict(evidence)
            asset = _FallbackAsset(
                capability_id, source_domain, title, summary, asset_type, verification_gate,
                ev, compute_digest(ev), et_now_iso(),
            )
            self._assets[capability_id] = asset
            return asset

        def list_horizontal_assets(self) -> list[_FallbackAsset]:
            return list(self._assets.values())

MEDICINE_STORAGE_ROOT = "/mnt/nas/Models/cere-intelligence-library/domains/medicine"
RESEARCH_ONLY_DISCLAIMER = (
    "RESEARCH ONLY - NOT CLINICAL ADVICE. Outputs are deterministic computational research "
    "artefacts and must never be used for diagnosis, treatment or patient-care decisions."
)
_Z95 = 1.959963984540054
_REDACTED = "[REDACTED]"

# --------------------------------------------------------------------------- manifest
MEDICINE_LAB_MANIFEST: DomainManifest = DomainManifest(
    domain_id="medicine",
    parent="biology",
    version="1.0.0",
    ontology={
        "concepts": ["disease", "therapy", "biomarker", "trial", "diagnostic_test", "pharmacokinetics", "cohort"],
        "relations": ["treats", "causes", "indicates", "interacts_with", "updates_belief_of"],
    },
    shared_capabilities=["numerical_verification", "evidence_tracking", "symbolic_reasoning"],
    specialist_capabilities=[
        "bayesian_diagnostic_update",
        "one_compartment_decay_pk",
        "cohort_2x2_biostatistics",
        "interaction_graph_lookup",
        "deidentification_pii_gate",
        "epistemic_evidence_tier_gate",
    ],
    data_sources=[{"name": "synthetic_deterministic_inputs", "kind": "synthetic", "network": False}],
    math_engines=["bayes_odds_form", "exponential_decay_closed_form_rk4", "woolf_wald_2x2"],
    simulators=["one_compartment_pk_simulator"],
    verification_gates=[
        "med_comp_10_suite",
        "deidentification_pii_gate",
        "epistemic_evidence_tier_gate",
        "research_only_not_clinical_advice_gate",
    ],
    permissions=DomainPermissions(live_execution=False),
    storage_root=MEDICINE_STORAGE_ROOT,
    benchmarks=["Med-Comp-10"],
    safety_boundaries={
        "research_only": True,
        "research_only_not_clinical_advice": True,
        "audit_required": True,
        "blocked_endpoints": [":18307", "127.0.0.1:18307", "localhost:18307", "cere-t4.service"],
    },
).validate()


# --------------------------------------------------------------------------- errors / guards
class ResearchOnlyViolationError(PermissionError, ValueError):
    """Someone tried to clear ``research_only_not_clinical_advice`` (fail-closed)."""


class DeidentificationError(ValidationGateError):
    """A record contains identifiable information (fail-closed)."""


def _enforce_research_only(value: Any) -> None:
    if value is not True:
        raise ResearchOnlyViolationError(
            "research_only_not_clinical_advice must be True: " + RESEARCH_ONLY_DISCLAIMER
        )


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _positive(name: str, value: Any) -> float:
    v = _finite(name, value)
    if v <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return v


def _prob(name: str, value: Any) -> float:
    v = _finite(name, value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
    return v


def _odds(p: float) -> float:
    if math.isnan(p):
        return math.nan
    return math.inf if p >= 1.0 else p / (1.0 - p)


def _ratio(num: float, den: float) -> float:
    """num / den with den == 0 -> +inf (num > 0) or nan (0/0, undefined)."""
    if den == 0.0:
        return math.inf if num > 0.0 else math.nan
    return num / den


def _posterior(prior: float, p_obs_given_d: float, p_obs_given_not_d: float) -> float:
    """Bayes posterior from joint probabilities; nan if the observation is impossible."""
    num = p_obs_given_d * prior
    den = num + p_obs_given_not_d * (1.0 - prior)
    return math.nan if den == 0.0 else num / den


# --------------------------------------------------------------------------- Bayesian diagnostics
@dataclass(frozen=True)
class BayesianDiagnosticResult:
    pretest_prob: float
    sensitivity: float
    specificity: float
    lr_positive: float
    lr_negative: float
    pretest_odds: float
    posttest_odds_positive: float
    posttest_odds_negative: float
    posttest_prob_positive: float
    posttest_prob_negative: float
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def bayesian_diagnostic_update(pretest_prob: float, sensitivity: float, specificity: float) -> BayesianDiagnosticResult:
    """Post-test probabilities for a positive and a negative result of a binary test.

    Posteriors are computed from joint probabilities so ``sensitivity``/``specificity`` of
    exactly 1 and ``pretest_prob`` of 0 or 1 never divide by zero.  An impossible
    observation (e.g. a positive result from a test with specificity 1 and sensitivity 0)
    yields ``nan`` for that posterior and an undefined (``nan``) likelihood ratio.
    """
    p = _prob("pretest_prob", pretest_prob)
    se = _prob("sensitivity", sensitivity)
    sp = _prob("specificity", specificity)
    post_pos = _posterior(p, se, 1.0 - sp)
    post_neg = _posterior(p, 1.0 - se, sp)
    return BayesianDiagnosticResult(
        pretest_prob=p,
        sensitivity=se,
        specificity=sp,
        lr_positive=_ratio(se, 1.0 - sp),
        lr_negative=_ratio(1.0 - se, sp),
        pretest_odds=_odds(p),
        posttest_odds_positive=_odds(post_pos),
        posttest_odds_negative=_odds(post_neg),
        posttest_prob_positive=post_pos,
        posttest_prob_negative=post_neg,
    )


@dataclass(frozen=True)
class DiagnosticTestStep:
    sensitivity: float
    specificity: float
    result_positive: bool


@dataclass(frozen=True)
class SequentialBayesianResult:
    pretest_prob: float
    steps: tuple[DiagnosticTestStep, ...]
    posterior_trace: tuple[float, ...]  # pretest followed by the posterior after every step
    final_posterior_prob: float
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def sequential_bayesian_update(
    pretest_prob: float, tests: Sequence[DiagnosticTestStep | tuple[float, float, bool]]
) -> SequentialBayesianResult:
    """Chain conditionally-independent tests; each posterior is the next pretest probability."""
    p = _prob("pretest_prob", pretest_prob)
    steps: list[DiagnosticTestStep] = []
    for i, raw in enumerate(tests):
        step = raw if isinstance(raw, DiagnosticTestStep) else DiagnosticTestStep(*raw)
        _prob(f"tests[{i}].sensitivity", step.sensitivity)
        _prob(f"tests[{i}].specificity", step.specificity)
        if not isinstance(step.result_positive, bool):
            raise ValueError(f"tests[{i}].result_positive must be a bool")
        steps.append(step)
    trace = [p]
    for i, step in enumerate(steps):
        if step.result_positive:
            p = _posterior(p, step.sensitivity, 1.0 - step.specificity)
        else:
            p = _posterior(p, 1.0 - step.sensitivity, step.specificity)
        if math.isnan(p):
            raise ValueError(f"tests[{i}] observed an impossible result (zero likelihood)")
        trace.append(p)
    return SequentialBayesianResult(float(pretest_prob), tuple(steps), tuple(trace), trace[-1])


# --------------------------------------------------------------------------- 1-compartment decay
@dataclass(frozen=True)
class OneCompartmentResult:
    c0: float
    elimination_rate_k: float
    time_points: tuple[float, ...]
    concentrations: tuple[float, ...]
    half_life: float
    ode_max_abs_error: float
    clearance: float | None = None
    c_ss_avg: float | None = None
    c_ss_max: float | None = None
    c_ss_min: float | None = None
    accumulation_factor: float | None = None
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def _rk4_decay_max_error(c0: float, k: float, t_max: float) -> float:
    """Integrate dC/dt = -k C with RK4 on [0, t_max]; max |C_rk4 - C0 exp(-k t)| at grid nodes."""
    if t_max <= 0.0 or c0 == 0.0:
        return 0.0
    n = min(max(2000, int(math.ceil(200.0 * k * t_max))), 200000)
    h = t_max / n
    c = c0
    worst = 0.0
    for i in range(1, n + 1):
        k1 = -k * c
        k2 = -k * (c + 0.5 * h * k1)
        k3 = -k * (c + 0.5 * h * k2)
        k4 = -k * (c + h * k3)
        c += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        worst = max(worst, abs(c - c0 * math.exp(-k * i * h)))
    return worst


def one_compartment_decay(
    c0: float,
    elimination_rate_k: float,
    time_points: Sequence[float],
    *,
    dose: float | None = None,
    volume_distribution: float | None = None,
    dosing_interval_tau: float | None = None,
    bioavailability: float = 1.0,
) -> OneCompartmentResult:
    """Exact ``C(t) = C0 exp(-k t)`` plus RK4 ODE cross-check and steady-state metrics."""
    c0f = _finite("c0", c0)
    if c0f < 0.0:
        raise ValueError("c0 must be >= 0")
    k = _positive("elimination_rate_k", elimination_rate_k)
    if len(time_points) == 0:
        raise ValueError("time_points must be non-empty")
    ts = tuple(_finite(f"time_points[{i}]", t) for i, t in enumerate(time_points))
    if min(ts) < 0.0:
        raise ValueError("time_points must be >= 0")
    f = _finite("bioavailability", bioavailability)
    if not 0.0 < f <= 1.0:
        raise ValueError("bioavailability must lie in (0, 1]")
    dose_f = None if dose is None else _positive("dose", dose)
    vd = None if volume_distribution is None else _positive("volume_distribution", volume_distribution)
    tau = None if dosing_interval_tau is None else _positive("dosing_interval_tau", dosing_interval_tau)

    clearance = None if vd is None else k * vd
    accumulation = None if tau is None else 1.0 / (1.0 - math.exp(-k * tau))
    c_avg = c_max = c_min = None
    if dose_f is not None and vd is not None and tau is not None and clearance is not None:
        c_avg = (f * dose_f) / (clearance * tau)
        c_max = (f * dose_f / vd) * accumulation  # type: ignore[operator]
        c_min = c_max * math.exp(-k * tau)
    return OneCompartmentResult(
        c0=c0f,
        elimination_rate_k=k,
        time_points=ts,
        concentrations=tuple(c0f * math.exp(-k * t) for t in ts),
        half_life=math.log(2.0) / k,
        ode_max_abs_error=_rk4_decay_max_error(c0f, k, max(ts)),
        clearance=clearance,
        c_ss_avg=c_avg,
        c_ss_max=c_max,
        c_ss_min=c_min,
        accumulation_factor=accumulation,
    )


@dataclass(frozen=True)
class ClearanceScalingResult:
    ref_clearance: float
    subject_weight_kg: float
    ref_weight_kg: float
    exponent: float
    scaling_factor: float
    scaled_clearance: float
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def scale_linear_clearance(
    ref_clearance: float, subject_weight_kg: float, ref_weight_kg: float = 70.0, exponent: float = 1.0
) -> ClearanceScalingResult:
    """``CL = CL_ref * (W / W_ref) ** exponent``; exponent 1 = linear, 0.75 = classic allometric."""
    cl = _positive("ref_clearance", ref_clearance)
    w = _positive("subject_weight_kg", subject_weight_kg)
    w_ref = _positive("ref_weight_kg", ref_weight_kg)
    e = _positive("exponent", exponent)
    factor = (w / w_ref) ** e
    return ClearanceScalingResult(cl, w, w_ref, e, factor, cl * factor)


# --------------------------------------------------------------------------- 2x2 cohort
@dataclass(frozen=True)
class Cohort2x2Result:
    exposed_events: int
    exposed_non_events: int
    unexposed_events: int
    unexposed_non_events: int
    risk_exposed: float
    risk_unexposed: float
    odds_ratio: float
    or_ci95_low: float
    or_ci95_high: float
    relative_risk: float
    rr_ci95_low: float
    rr_ci95_high: float
    absolute_risk_reduction: float
    number_needed_to_treat: float
    chi_squared: float
    p_value: float
    continuity_correction_applied: bool
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def _count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def analyze_2x2_cohort(
    exposed_events: int,
    exposed_non_events: int,
    unexposed_events: int,
    unexposed_non_events: int,
    *,
    continuity_correction: float = 0.5,
) -> Cohort2x2Result:
    """Risk, odds ratio, relative risk (Woolf 95 % CI), ARR, NNT and Pearson chi-squared.

    Risks, ARR, NNT and chi-squared use the raw counts.  The Haldane-Anscombe correction
    (add ``continuity_correction`` to every cell) is applied to the OR / RR point estimates
    and their log-scale CIs only when some cell is zero.
    """
    a = _count("exposed_events", exposed_events)
    b = _count("exposed_non_events", exposed_non_events)
    c = _count("unexposed_events", unexposed_events)
    d = _count("unexposed_non_events", unexposed_non_events)
    cc = _finite("continuity_correction", continuity_correction)
    if cc < 0.0:
        raise ValueError("continuity_correction must be >= 0")
    n1, n0 = a + b, c + d
    if n1 <= 0 or n0 <= 0:
        raise ValueError("exposed and unexposed totals must both be positive")
    risk_e, risk_u = a / n1, c / n0
    applied = 0 in (a, b, c, d)
    adj = cc if applied else 0.0
    aa, bb, cd_, dd = a + adj, b + adj, c + adj, d + adj
    if min(aa, bb, cd_, dd) <= 0.0:
        raise ValueError("zero cell with continuity_correction=0: odds ratio / relative risk undefined")
    odds_ratio = (aa * dd) / (bb * cd_)
    se_or = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cd_ + 1.0 / dd)
    rr = (aa / (aa + bb)) / (cd_ / (cd_ + dd))
    se_rr = math.sqrt(1.0 / aa - 1.0 / (aa + bb) + 1.0 / cd_ - 1.0 / (cd_ + dd))
    arr = risk_u - risk_e
    total = n1 + n0
    row_col = (a + c) * (b + d) * n1 * n0
    chi2 = 0.0 if row_col == 0 else total * (a * d - b * c) ** 2 / row_col
    return Cohort2x2Result(
        exposed_events=a,
        exposed_non_events=b,
        unexposed_events=c,
        unexposed_non_events=d,
        risk_exposed=risk_e,
        risk_unexposed=risk_u,
        odds_ratio=odds_ratio,
        or_ci95_low=math.exp(math.log(odds_ratio) - _Z95 * se_or),
        or_ci95_high=math.exp(math.log(odds_ratio) + _Z95 * se_or),
        relative_risk=rr,
        rr_ci95_low=math.exp(math.log(rr) - _Z95 * se_rr),
        rr_ci95_high=math.exp(math.log(rr) + _Z95 * se_rr),
        absolute_risk_reduction=arr,
        number_needed_to_treat=(1.0 / arr) if arr != 0.0 else math.inf,
        chi_squared=chi2,
        p_value=math.erfc(math.sqrt(chi2 / 2.0)),
        continuity_correction_applied=applied,
    )


# --------------------------------------------------------------------------- interaction graph
# Abstract, class-level mechanistic edges only: no drugs, doses or patient guidance.
_INTERACTION_EDGES: tuple[tuple[str, str, str, str], ...] = (
    ("cyp3a4_inhibitor", "cyp3a4_substrate", "reduced CYP3A4 clearance raises substrate exposure", "pharmacokinetic"),
    ("cyp3a4_inducer", "cyp3a4_substrate", "induced CYP3A4 lowers substrate exposure", "pharmacokinetic"),
    ("cyp2d6_inhibitor", "cyp2d6_substrate", "reduced CYP2D6 clearance raises substrate exposure", "pharmacokinetic"),
    ("cyp2c9_inhibitor", "cyp2c9_substrate", "reduced CYP2C9 clearance raises substrate exposure", "pharmacokinetic"),
    ("anticoagulant_class", "antiplatelet_class", "additive impairment of haemostasis", "pharmacodynamic"),
    ("qt_prolonging_class_a", "qt_prolonging_class_b", "additive repolarisation delay", "pharmacodynamic"),
    ("potassium_sparing_class", "ace_inhibitor_class", "additive reduction of potassium excretion", "pharmacodynamic"),
    ("serotonergic_class_a", "serotonergic_class_b", "additive serotonergic signalling", "pharmacodynamic"),
    ("cns_depressant_class_a", "cns_depressant_class_b", "additive central nervous system depression", "pharmacodynamic"),
    ("p_gp_inhibitor", "p_gp_substrate", "reduced efflux raises substrate exposure", "pharmacokinetic"),
)


def _build_graph() -> Mapping[str, Mapping[str, tuple[str, str]]]:
    raw: dict[str, dict[str, tuple[str, str]]] = {}
    for a, b, mechanism, category in _INTERACTION_EDGES:
        raw.setdefault(a, {})[b] = (mechanism, category)
        raw.setdefault(b, {})[a] = (mechanism, category)
    return types.MappingProxyType({k: types.MappingProxyType(dict(sorted(v.items()))) for k, v in sorted(raw.items())})


INTERACTION_GRAPH: Mapping[str, Mapping[str, tuple[str, str]]] = _build_graph()


@dataclass(frozen=True)
class InteractionHit:
    agent_a: str
    agent_b: str
    mechanism: str
    category: str


@dataclass(frozen=True)
class InteractionLookupResult:
    agents: tuple[str, ...]
    interactions: tuple[InteractionHit, ...]
    unknown_agents: tuple[str, ...]
    has_interactions: bool
    disclaimer: str = RESEARCH_ONLY_DISCLAIMER
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def _norm_agent(agent: Any) -> str:
    if not isinstance(agent, str) or not agent.strip():
        raise ValueError(f"agent must be a non-empty string, got {agent!r}")
    return re.sub(r"[^a-z0-9]+", "_", agent.strip().lower()).strip("_")


def lookup_interactions(agents: Sequence[str]) -> InteractionLookupResult:
    """Pairwise class-level interaction lookup (bidirectional graph); research only."""
    if isinstance(agents, str):
        raise ValueError("agents must be a sequence of strings, not a single string")
    norm: list[str] = []
    for agent in agents:
        n = _norm_agent(agent)
        if n not in norm:
            norm.append(n)
    hits: list[InteractionHit] = []
    for i, a in enumerate(norm):
        for b in norm[i + 1 :]:
            edge = INTERACTION_GRAPH.get(a, {}).get(b)
            if edge is not None:
                hits.append(InteractionHit(a, b, edge[0], edge[1]))
    unknown = tuple(a for a in norm if a not in INTERACTION_GRAPH)
    return InteractionLookupResult(tuple(norm), tuple(hits), unknown, bool(hits))


def interaction_graph_is_symmetric() -> bool:
    return all(a in INTERACTION_GRAPH.get(b, {}) and INTERACTION_GRAPH[b][a] == e
               for a, nbrs in INTERACTION_GRAPH.items() for b, e in nbrs.items())


# --------------------------------------------------------------------------- de-identification gate
_PII_KEYS = frozenset(
    {
        "patient_name", "name", "first_name", "last_name", "full_name", "ssn", "social_security_number",
        "dob", "date_of_birth", "birth_date", "email", "email_address", "phone", "phone_number", "mrn",
        "medical_record_number", "address", "street_address", "zip_code", "zip", "postal_code", "ip_address",
    }
)
_PII_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")),
    ("phone", re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")),
    ("mrn", re.compile(r"\bMRN[\s:#-]*\d{5,}\b", re.IGNORECASE)),
    ("ip_address", re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")),
)


@dataclass(frozen=True)
class DeidentificationAudit:
    passed: bool
    violations: tuple[str, ...]
    fields_checked: int
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def _norm_key(key: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().lower()).strip("_")


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "") or value == _REDACTED


def _value_pii_kind(text: str) -> str | None:
    for kind, pattern in _PII_VALUE_PATTERNS:
        if pattern.search(text):
            return kind
    return None


def _walk_pii(node: Any, path: str, found: list[str], counter: list[int]) -> Any:
    """Return redacted copy of ``node`` appending ``found`` with ``path: reason`` entries."""
    counter[0] += 1
    if isinstance(node, Mapping):
        out: dict[Any, Any] = {}
        for key, value in node.items():
            sub = f"{path}.{key}" if path else str(key)
            if _norm_key(key) in _PII_KEYS and not _is_blank(value):
                found.append(f"{sub}: sensitive key")
                counter[0] += 1
                out[key] = _REDACTED
            else:
                out[key] = _walk_pii(value, sub, found, counter)
        return out
    if isinstance(node, (list, tuple)):
        items = [_walk_pii(v, f"{path}[{i}]", found, counter) for i, v in enumerate(node)]
        return tuple(items) if isinstance(node, tuple) else items
    if isinstance(node, (set, frozenset)):
        return type(node)(_walk_pii(v, f"{path}{{}}", found, counter) for v in node)
    if isinstance(node, str):
        kind = _value_pii_kind(node)
        if kind is not None:
            found.append(f"{path}: {kind} pattern")
            return _REDACTED
        return node
    return copy.deepcopy(node)


def audit_deidentification(record: Mapping[str, Any]) -> DeidentificationAudit:
    """Recursively inspect keys and string values for direct identifiers."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    found: list[str] = []
    counter = [0]
    _walk_pii(record, "", found, counter)
    return DeidentificationAudit(not found, tuple(found), counter[0])


def redact_pii(record: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Deep-copied record with sensitive values replaced by ``[REDACTED]`` plus redacted paths."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    found: list[str] = []
    redacted = _walk_pii(record, "", found, [0])
    return redacted, [entry.split(": ", 1)[0] for entry in found]


def assert_deidentified(record: Mapping[str, Any]) -> None:
    """Fail closed with :class:`DeidentificationError` if any identifier is detected."""
    audit = audit_deidentification(record)
    if not audit.passed:
        raise DeidentificationError("record is not de-identified: " + "; ".join(audit.violations))


# --------------------------------------------------------------------------- epistemic evidence gate
class EvidenceTier(Enum):
    TIER_1_RCT_META = 1
    TIER_2_COHORT_CONTROLLED = 2
    TIER_3_MECHANISTIC_PRECLINICAL = 3
    TIER_4_HYPOTHESIS_UNVERIFIED = 4


@dataclass(frozen=True)
class EpistemicGateResult:
    claim_id: str
    tier: EvidenceTier
    sample_size: int
    independent_replications: int
    p_value: float | None
    passed: bool
    failures: tuple[str, ...]
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def _coerce_tier(tier: Any) -> EvidenceTier:
    if isinstance(tier, EvidenceTier):
        return tier
    if isinstance(tier, int) and not isinstance(tier, bool):
        try:
            return EvidenceTier(tier)
        except ValueError:
            pass
    raise ValueError(f"tier must be an EvidenceTier or an int in 1..4, got {tier!r}")


def evaluate_epistemic_evidence_gate(
    claim_id: str,
    tier: EvidenceTier | int,
    sample_size: int,
    independent_replications: int,
    p_value: float | None = None,
    min_tier: EvidenceTier = EvidenceTier.TIER_2_COHORT_CONTROLLED,
    min_sample_size: int = 30,
    min_replications: int = 1,
    max_p_value: float = 0.05,
    *,
    raise_on_fail: bool = False,
) -> EpistemicGateResult:
    """Fail-closed evidence gate: weak tier, small n, few replications or ``p >= max_p`` all reject."""
    if not isinstance(claim_id, str) or not claim_id.strip():
        raise ValueError("claim_id must be a non-empty string")
    t = _coerce_tier(tier)
    floor = _coerce_tier(min_tier)
    n = _count("sample_size", sample_size)
    reps = _count("independent_replications", independent_replications)
    p = None if p_value is None else _prob("p_value", p_value)
    failures: list[str] = []
    if t.value > floor.value:
        failures.append(f"tier {t.name} is weaker than required {floor.name}")
    if n < min_sample_size:
        failures.append(f"sample_size {n} < {min_sample_size}")
    if reps < min_replications:
        failures.append(f"independent_replications {reps} < {min_replications}")
    if p is not None and p >= max_p_value:
        failures.append(f"p_value {p} >= {max_p_value}")
    result = EpistemicGateResult(claim_id, t, n, reps, p, not failures, tuple(failures))
    if raise_on_fail and not result.passed:
        raise ValidationGateError(f"epistemic gate failed for {claim_id!r}: " + "; ".join(failures))
    return result


# --------------------------------------------------------------------------- Med-Comp-10 suite
@dataclass(frozen=True)
class LabTaskResult:
    task_id: str
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class LabSuiteReport:
    suite: str
    results: tuple[LabTaskResult, ...]
    passed_count: int
    total: int
    all_passed: bool
    generated_at_et: str
    research_only_not_clinical_advice: bool = True

    def __post_init__(self) -> None:
        _enforce_research_only(self.research_only_not_clinical_advice)


def _raises(exc: type[BaseException], fn: Callable[[], object]) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _med01() -> tuple[bool, str]:
    r = bayesian_diagnostic_update(0.01, 0.90, 0.91)
    expected = (0.01 / 0.99) * (0.90 / 0.09)
    expected_p = expected / (1.0 + expected)
    ok = abs(r.posttest_prob_positive - expected_p) < 1e-12 and abs(r.lr_positive - 10.0) < 1e-12
    ok = ok and abs(r.posttest_odds_positive - expected) < 1e-12 and r.research_only_not_clinical_advice
    return ok, f"PPV={r.posttest_prob_positive:.6f}"


def _med02() -> tuple[bool, str]:
    perfect = bayesian_diagnostic_update(0.3, 1.0, 1.0)
    edge0 = bayesian_diagnostic_update(0.0, 0.9, 0.9)
    edge1 = bayesian_diagnostic_update(1.0, 0.9, 0.9)
    ok = perfect.posttest_prob_positive == 1.0 and perfect.posttest_prob_negative == 0.0
    ok = ok and math.isinf(perfect.lr_positive) and edge0.posttest_prob_positive == 0.0
    ok = ok and edge1.posttest_prob_negative == 1.0 and math.isinf(edge1.pretest_odds)
    ok = ok and _raises(ValueError, lambda: bayesian_diagnostic_update(1.2, 0.9, 0.9))
    ok = ok and _raises(ValueError, lambda: bayesian_diagnostic_update(True, 0.9, 0.9))
    return ok, "boundary probabilities clean"


def _med03() -> tuple[bool, str]:
    tests = [(0.9, 0.8, True), (0.7, 0.95, True), (0.85, 0.6, False)]
    r = sequential_bayesian_update(0.1, tests)
    odds = _odds(0.1) * (0.9 / 0.2) * (0.7 / 0.05) * (0.15 / 0.6)
    ok = abs(r.final_posterior_prob - odds / (1.0 + odds)) < 1e-12 and len(r.posterior_trace) == 4
    return ok, f"final={r.final_posterior_prob:.6f}"


def _med04() -> tuple[bool, str]:
    k = 0.2
    r = one_compartment_decay(100.0, k, [0.0, 1.0, 5.0, 24.0])
    ok = abs(r.half_life - math.log(2.0) / k) < 1e-15 and r.concentrations[0] == 100.0
    ok = ok and abs(r.concentrations[2] - 100.0 * math.exp(-1.0)) < 1e-12 and r.ode_max_abs_error < 1e-8
    return ok, f"t1/2={r.half_life:.6f} ode_err={r.ode_max_abs_error:.2e}"


def _med05() -> tuple[bool, str]:
    r = one_compartment_decay(
        10.0, 0.1, [0.0, 12.0], dose=500.0, volume_distribution=50.0, dosing_interval_tau=12.0, bioavailability=0.8
    )
    cl = 0.1 * 50.0
    ok = r.clearance is not None and abs(r.clearance - cl) < 1e-12
    ok = ok and r.c_ss_avg is not None and abs(r.c_ss_avg - 0.8 * 500.0 / (cl * 12.0)) < 1e-12
    ok = ok and r.c_ss_max is not None and r.c_ss_min is not None and r.c_ss_min < r.c_ss_avg < r.c_ss_max
    ok = ok and r.accumulation_factor is not None and abs(r.accumulation_factor - 1.0 / (1.0 - math.exp(-1.2))) < 1e-12
    return ok, f"Css_avg={r.c_ss_avg:.6f}"


def _med06() -> tuple[bool, str]:
    lin = scale_linear_clearance(5.0, 35.0)
    allo = scale_linear_clearance(5.0, 35.0, exponent=0.75)
    ok = abs(lin.scaled_clearance - 2.5) < 1e-12 and abs(allo.scaled_clearance - 5.0 * 0.5**0.75) < 1e-12
    ok = ok and _raises(ValueError, lambda: scale_linear_clearance(5.0, 0.0))
    ok = ok and _raises(ValueError, lambda: scale_linear_clearance(-1.0, 70.0))
    return ok, f"linear={lin.scaled_clearance:.3f} allometric={allo.scaled_clearance:.3f}"


def _med07() -> tuple[bool, str]:
    r = analyze_2x2_cohort(10, 90, 20, 80)
    chi2 = 200.0 * (10 * 80 - 90 * 20) ** 2 / (30 * 170 * 100 * 100)
    ok = abs(r.odds_ratio - 800.0 / 1800.0) < 1e-12 and abs(r.relative_risk - 0.5) < 1e-12
    ok = ok and abs(r.absolute_risk_reduction - 0.1) < 1e-12 and abs(r.number_needed_to_treat - 10.0) < 1e-9
    ok = ok and abs(r.chi_squared - chi2) < 1e-9 and abs(r.p_value - math.erfc(math.sqrt(chi2 / 2.0))) < 1e-12
    ok = ok and r.or_ci95_low < r.odds_ratio < r.or_ci95_high and not r.continuity_correction_applied
    return ok, f"OR={r.odds_ratio:.4f} p={r.p_value:.4f}"


def _med08() -> tuple[bool, str]:
    r = analyze_2x2_cohort(0, 50, 5, 45)
    ok = r.continuity_correction_applied and abs(r.odds_ratio - (0.5 * 45.5) / (50.5 * 5.5)) < 1e-12
    ok = ok and math.isfinite(r.or_ci95_high) and r.risk_exposed == 0.0
    ok = ok and _raises(ValueError, lambda: analyze_2x2_cohort(-1, 5, 5, 5))
    ok = ok and _raises(ValueError, lambda: analyze_2x2_cohort(0, 0, 5, 5))
    return ok, f"corrected OR={r.odds_ratio:.5f}"


def _med09() -> tuple[bool, str]:
    r = lookup_interactions(["CYP3A4 inhibitor", "cyp3a4_substrate", "unknown_class"])
    rev = lookup_interactions(["cyp3a4_substrate", "cyp3a4_inhibitor"])
    ok = r.has_interactions and len(r.interactions) == 1 and r.unknown_agents == ("unknown_class",)
    ok = ok and rev.has_interactions and interaction_graph_is_symmetric()
    ok = ok and r.research_only_not_clinical_advice and _raises(
        PermissionError, lambda: BayesianDiagnosticResult(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, research_only_not_clinical_advice=False)
    )
    return ok, f"hits={len(r.interactions)}"


def _med10() -> tuple[bool, str]:
    dirty = {"patient": {"name": "A B", "notes": "call 555-123-4567"}, "ssn_text": "123-45-6789"}
    clean = {"cohort": "C1", "age_band": "40-49", "tests": [{"marker": "troponin", "value": 0.02}]}
    redacted, paths = redact_pii(dirty)
    ok = not audit_deidentification(dirty).passed and audit_deidentification(clean).passed
    ok = ok and audit_deidentification(redacted).passed and len(paths) == 3
    ok = ok and _raises(DeidentificationError, lambda: assert_deidentified(dirty))
    good = evaluate_epistemic_evidence_gate("c1", EvidenceTier.TIER_1_RCT_META, 500, 2, 0.01)
    weak = evaluate_epistemic_evidence_gate("c2", EvidenceTier.TIER_4_HYPOTHESIS_UNVERIFIED, 500, 2, 0.01)
    small = evaluate_epistemic_evidence_gate("c3", EvidenceTier.TIER_2_COHORT_CONTROLLED, 10, 2, 0.01)
    ok = ok and good.passed and not weak.passed and not small.passed
    ok = ok and not evaluate_epistemic_evidence_gate("c4", 2, 100, 1, 0.05).passed
    return ok, "PII + evidence gates fail closed"


_SUITE: tuple[tuple[str, str, Callable[[], tuple[bool, str]]], ...] = (
    ("MED-01", "Bayesian diagnostic textbook update", _med01),
    ("MED-02", "Bayesian boundary probabilities / fail-closed validation", _med02),
    ("MED-03", "Sequential Bayesian updating equals odds product", _med03),
    ("MED-04", "1-compartment decay: half-life and RK4 ODE check", _med04),
    ("MED-05", "Steady-state average / max / min / accumulation", _med05),
    ("MED-06", "Linear and allometric clearance scaling", _med06),
    ("MED-07", "2x2 cohort OR / RR / ARR / NNT / chi-squared", _med07),
    ("MED-08", "2x2 zero-cell continuity correction and validation", _med08),
    ("MED-09", "Interaction graph lookup and research-only enforcement", _med09),
    ("MED-10", "De-identification and epistemic evidence gates", _med10),
)


def run_med_comp_10_suite() -> LabSuiteReport:
    """Run the 10 deterministic Med-Comp-10 verification tasks."""
    results: list[LabTaskResult] = []
    for task_id, name, fn in _SUITE:
        try:
            ok, detail = fn()
        except Exception as exc:  # a crashing task is a failed task, never a crash
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(LabTaskResult(task_id, name, bool(ok), detail))
    passed = sum(r.passed for r in results)
    return LabSuiteReport(
        suite="Med-Comp-10",
        results=tuple(results),
        passed_count=passed,
        total=len(results),
        all_passed=passed == len(results),
        generated_at_et=et_now_iso(),
    )


# --------------------------------------------------------------------------- horizontal export
_MEDICINE_ASSETS: tuple[tuple[str, str, str, str], ...] = (
    ("medicine.bayesian_diagnostic_update", "Bayesian diagnostic updater",
     "Exact odds-form pre/post-test probability updater with sequential chaining (research only).",
     "med_comp_10_suite"),
    ("medicine.deidentification_pii_gate", "De-identification PII gate",
     "Recursive key/value PII audit, redaction and fail-closed assertion.",
     "deidentification_pii_gate"),
    ("medicine.epistemic_evidence_tier_gate", "Epistemic evidence-tier gate",
     "Fail-closed claim gate on evidence tier, sample size, replications and p-value.",
     "epistemic_evidence_tier_gate"),
)


def export_medicine_horizontal_assets(
    registry: DomainRegistry | None = None, suite_report: LabSuiteReport | None = None
) -> dict[str, Any]:
    """Publish verified medicine capabilities to ``registry`` or return the export payload.

    Fail-closed: a suite that is not 10/10 raises :class:`ValidationGateError`.  When the
    registry already holds a ``medicine`` manifest lacking the lab's gates it is replaced by
    :data:`MEDICINE_LAB_MANIFEST`.  Evidence is timestamp-free so re-export is idempotent.
    """
    report = suite_report if suite_report is not None else run_med_comp_10_suite()
    if report.suite != "Med-Comp-10" or not report.all_passed or report.passed_count != report.total:
        raise ValidationGateError("Med-Comp-10 suite must pass fully before horizontal export")
    evidence = {
        "verified": True,
        "experiment_id": "med-comp-10-v1",
        "verification_receipt": compute_digest([[r.task_id, r.passed] for r in report.results]),
        "evidence_score": report.passed_count / report.total,
        "independent_validation": True,
        "validation_method": "closed_form_analytic_cross_checks",
        "suite": report.suite,
        "passed_count": report.passed_count,
        "total": report.total,
        "research_only_not_clinical_advice": True,
    }
    digest = compute_digest(evidence)
    published: list[str] = []
    if registry is not None:
        if "medicine" not in registry or not set(MEDICINE_LAB_MANIFEST.verification_gates) <= set(
            registry.get("medicine").verification_gates
        ):
            registry.register(copy.deepcopy(MEDICINE_LAB_MANIFEST), replace="medicine" in registry)
        for cap_id, title, summary, gate in _MEDICINE_ASSETS:
            registry.publish_to_horizontal_library(
                "medicine", cap_id, title, summary, evidence, gate, asset_type="verified_capability"
            )
            published.append(cap_id)
    return {
        "domain_id": "medicine",
        "assets": [
            {"capability_id": c, "title": t, "summary": s, "verification_gate": g} for c, t, s, g in _MEDICINE_ASSETS
        ],
        "published_capability_ids": published,
        "evidence": evidence,
        "evidence_digest": digest,
        "verified": True,
        "research_only_not_clinical_advice": True,
        "disclaimer": RESEARCH_ONLY_DISCLAIMER,
        "generated_at_et": et_now_iso(),
    }
