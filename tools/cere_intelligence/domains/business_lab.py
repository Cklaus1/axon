"""Business Lab: SaaS unit economics, corporate valuation, queueing and A/B analytics.

Stdlib only. Heavy artefacts default to the UGREEN NAS library; no network I/O.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

try:  # Optional: a parallel PR owns the shared SDK. Labs work standalone without it.
    from tools.cere_intelligence.domains import domain_sdk
except ImportError:  # pragma: no cover - depends on whether the SDK has landed
    domain_sdk = None  # type: ignore[assignment]

DOMAIN_ID = "business"
DEFAULT_STORAGE_ROOT = "/mnt/nas/Models/cere-intelligence-library/domains/business"
LAB_VERSION = "1.0.0"
PARENT_DOMAIN: str | None = None  # top-level canonical domain (see domain_sdk.CANONICAL_20_DOMAINS)
BENCHMARK_NAME = "Business-Comp-10"
ET = ZoneInfo("America/New_York")

# Safety boundaries: never contact / touch production serving surfaces.
BLOCKED_ENDPOINTS: tuple[str, ...] = (
    ":18307",
    "127.0.0.1:18307",
    "localhost:18307",
    "cere-t4.service",
)
BLOCKED_PATHS: tuple[str, ...] = ("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",)
PROD_GPU_INDEX = 1


def now_et_iso() -> str:
    """Current Eastern Time, ISO-8601 with UTC offset (never UTC / 'Z')."""
    return datetime.now(ET).replace(microsecond=0).isoformat()


def is_blocked_endpoint(endpoint: str) -> bool:
    """True when ``endpoint`` names a hard-blocked production surface."""
    text = str(endpoint).lower()
    return any(token.lower() in text for token in (*BLOCKED_ENDPOINTS, *BLOCKED_PATHS))


# --------------------------------------------------------------------------- #
# Self-contained fallbacks compatible with domain_sdk's 16-section contract.   #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _LocalDomainPermissions:
    """Field-for-field mirror of ``domain_sdk.DomainPermissions``."""

    live_execution: bool = False
    external_network: bool = False
    prod_endpoint_access: bool = False
    allowed_environments: tuple[str, ...] = ("simulation", "research")
    blocked_endpoints: tuple[str, ...] = BLOCKED_ENDPOINTS


@dataclass
class _LocalDomainManifest:
    """Field-for-field mirror of ``domain_sdk.DomainManifest`` (16-section contract)."""

    domain_id: str
    parent: str | None = None
    version: str = LAB_VERSION
    ontology: dict[str, Any] = field(default_factory=lambda: {"concepts": [], "relations": []})
    shared_capabilities: list[str] = field(default_factory=list)
    specialist_capabilities: list[str] = field(default_factory=list)
    data_sources: list[dict[str, Any]] = field(default_factory=list)
    math_engines: list[str] = field(default_factory=list)
    simulators: list[str] = field(default_factory=list)
    verification_gates: list[str] = field(default_factory=list)
    permissions: Any = field(default_factory=_LocalDomainPermissions)
    portability: dict[str, Any] = field(default_factory=dict)
    contribution_policy: dict[str, Any] = field(default_factory=dict)
    storage_root: str = ""
    benchmarks: list[str] = field(default_factory=list)
    safety_boundaries: dict[str, Any] = field(default_factory=dict)
    created_at_et: str = ""


@dataclass
class _LocalHorizontalCapabilityAsset:
    """Field-for-field mirror of ``domain_sdk.HorizontalCapabilityAsset``."""

    capability_id: str
    source_domain: str
    title: str
    summary: str
    asset_type: str
    verification_gate: str
    evidence: dict[str, Any]
    evidence_digest: str
    published_at_et: str
    adoption_lineage: list[dict[str, str]] = field(default_factory=list)


def _sdk_attr(name: str, local: type) -> type:
    """SDK type ``name`` when ``domain_sdk`` is loaded (resolved at call time), else the local mirror."""
    candidate = getattr(domain_sdk, name, None) if domain_sdk is not None else None
    return candidate if isinstance(candidate, type) else local


DomainPermissions = _sdk_attr("DomainPermissions", _LocalDomainPermissions)
DomainManifest = _sdk_attr("DomainManifest", _LocalDomainManifest)
HorizontalCapabilityAsset = _sdk_attr("HorizontalCapabilityAsset", _LocalHorizontalCapabilityAsset)


def _jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses / enums / tuples into JSON-safe plain data."""
    if isinstance(obj, Enum):
        return _jsonable(obj.value)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return sorted((_jsonable(v) for v in obj), key=repr)
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return repr(obj)
    if hasattr(obj, "tolist"):
        return _jsonable(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _jsonable(obj.to_dict())
    return obj


def to_plain_dict(obj: Any) -> dict[str, Any]:
    """Plain-dict view of any lab object (manifest, asset, report)."""
    out = _jsonable(obj)
    return out if isinstance(out, dict) else {"value": out}


def sha256_digest(payload: Any) -> str:
    """Deterministic ``sha256:<hex>`` digest of canonical JSON."""
    blob = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _assemble_manifest(
    *,
    ontology: dict[str, Any],
    shared_capabilities: Sequence[str],
    specialist_capabilities: Sequence[str],
    data_sources: Sequence[dict[str, Any]],
    math_engines: Sequence[str],
    simulators: Sequence[str],
    verification_gates: Sequence[str],
    benchmarks: Sequence[str],
    portability: dict[str, Any],
    contribution_policy: dict[str, Any],
    storage_root: str,
    created_at_et: str | None,
    extra_safety: Mapping[str, Any] | None = None,
) -> Any:
    """Real SDK manifest when ``domain_sdk`` is loaded (validated), else the local mirror."""
    permissions = _sdk_attr("DomainPermissions", _LocalDomainPermissions)(
        live_execution=False,
        external_network=False,
        prod_endpoint_access=False,
        allowed_environments=("simulation", "research"),
        blocked_endpoints=BLOCKED_ENDPOINTS,
    )
    manifest = _sdk_attr("DomainManifest", _LocalDomainManifest)(
        domain_id=DOMAIN_ID,
        parent=PARENT_DOMAIN,
        version=LAB_VERSION,
        ontology=ontology,
        shared_capabilities=list(shared_capabilities),
        specialist_capabilities=list(specialist_capabilities),
        data_sources=list(data_sources),
        math_engines=list(math_engines),
        simulators=list(simulators),
        verification_gates=list(verification_gates),
        permissions=permissions,
        portability=portability,
        contribution_policy=contribution_policy,
        storage_root=storage_root,
        benchmarks=list(benchmarks),
        safety_boundaries={
            "research_only": True,
            "blocked_endpoints": list(BLOCKED_ENDPOINTS),
            "audit_required": True,
            "blocked_paths": list(BLOCKED_PATHS),
            "prod_gpu_index_blocked": PROD_GPU_INDEX,
            "network_calls": False,
            "secrets_logged": False,
            **(extra_safety or {}),
        },
        created_at_et=created_at_et or now_et_iso(),
    )
    if hasattr(manifest, "validate"):
        manifest.validate()
    return manifest


def _assemble_assets(specs: Sequence[Mapping[str, Any]], published_at_et: str | None) -> list[Any]:
    stamp = published_at_et or now_et_iso()
    asset_cls = _sdk_attr("HorizontalCapabilityAsset", _LocalHorizontalCapabilityAsset)
    assets = []
    for spec in specs:
        evidence = {
            "benchmark": BENCHMARK_NAME,
            "entrypoint": f"{DOMAIN_ID}:{spec['entrypoint']}",
            "lab_version": LAB_VERSION,
            "tags": list(spec.get("tags", ())),
            "research_only": True,
        }
        # Digest is over the capability definition only (timestamp excluded => deterministic).
        digest = sha256_digest({"capability": spec["name"], "asset_type": spec["kind"], **evidence})
        assets.append(
            asset_cls(
                capability_id=f"{DOMAIN_ID}.{spec['name']}",
                source_domain=DOMAIN_ID,
                title=spec["name"],
                summary=spec["description"],
                asset_type=spec["kind"],
                verification_gate=BENCHMARK_NAME,
                evidence=evidence,
                evidence_digest=digest,
                published_at_et=stamp,
                adoption_lineage=[],
            )
        )
    return assets


def manifest_sections(manifest: Any) -> dict[str, Any]:
    """Plain-dict view of a manifest (works for SDK or local manifest types)."""
    return to_plain_dict(manifest)


# --------------------------------------------------------------------------- #
# Verification-suite helpers                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class CaseResult:
    case_id: str
    title: str
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _run_case(case_id: str, title: str, fn: Callable[[], tuple[bool, dict[str, Any]]]) -> CaseResult:
    try:
        ok, detail = fn()
        return CaseResult(case_id, title, bool(ok), detail)
    except Exception as exc:  # a crashing case is a failed case, never a crashed suite
        return CaseResult(case_id, title, False, {}, f"{type(exc).__name__}: {exc}")


@dataclass(kw_only=True)
class CompReport:
    benchmark: str
    domain_id: str
    passed: int
    total: int
    pass_rate: float
    verified_at_et: str
    cases: tuple[CaseResult, ...]


def _summarize(benchmark: str, cases: Sequence[CaseResult]) -> dict[str, Any]:
    passed = sum(1 for c in cases if c.passed)
    total = len(cases)
    return {
        "benchmark": benchmark,
        "domain_id": DOMAIN_ID,
        "passed": passed,
        "total": total,
        "pass_rate": passed / total if total else 0.0,
        "verified_at_et": now_et_iso(),
        "cases": tuple(cases),
    }


def _require_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


# =========================================================================== #
# SaaS / business unit economics                                               #
# =========================================================================== #
@dataclass(frozen=True)
class SaaSUnitEconomicsInput:
    arpu: float  # monthly average revenue per account
    gross_margin: float  # fraction in (0, 1]
    monthly_churn_rate: float  # fraction in (0, 1]
    sales_and_marketing_spend: float
    new_customers: float
    monthly_discount_rate: float = 0.0


@dataclass(frozen=True)
class SaaSUnitEconomicsResult:
    ltv: float
    discounted_ltv: float | None
    cac: float
    ltv_to_cac: float | None  # None when cac == 0 (unbounded ratio)
    cac_payback_months: float
    monthly_gross_profit_per_customer: float
    expected_lifetime_months: float


def compute_saas_unit_economics(
    arpu: float,
    gross_margin: float,
    monthly_churn_rate: float,
    sales_and_marketing_spend: float,
    new_customers: float,
    *,
    monthly_discount_rate: float = 0.0,
) -> SaaSUnitEconomicsResult:
    """LTV, CAC, LTV/CAC and gross-margin-adjusted CAC payback.

    ``ltv_to_cac`` is ``None`` when CAC is exactly zero (organic growth: the ratio is unbounded).
    """
    arpu = _require_finite("arpu", arpu)
    gm = _require_finite("gross_margin", gross_margin)
    churn = _require_finite("monthly_churn_rate", monthly_churn_rate)
    spend = _require_finite("sales_and_marketing_spend", sales_and_marketing_spend)
    new = _require_finite("new_customers", new_customers)
    disc = _require_finite("monthly_discount_rate", monthly_discount_rate)
    if arpu <= 0:
        raise ValueError("arpu must be > 0")
    if not 0 < gm <= 1:
        raise ValueError("gross_margin must be in (0, 1]")
    if not 0 < churn <= 1:
        raise ValueError("monthly_churn_rate must be in (0, 1]")
    if new <= 0:
        raise ValueError("new_customers must be > 0")
    if spend < 0:
        raise ValueError("sales_and_marketing_spend must be >= 0")
    if disc < 0:
        raise ValueError("monthly_discount_rate must be >= 0")
    gross_profit = arpu * gm
    ltv = gross_profit / churn
    discounted = gross_profit / (churn + disc) if disc > 0 else None
    cac = spend / new
    return SaaSUnitEconomicsResult(
        ltv=ltv,
        discounted_ltv=discounted,
        cac=cac,
        ltv_to_cac=(ltv / cac) if cac > 0 else None,
        cac_payback_months=cac / gross_profit,
        monthly_gross_profit_per_customer=gross_profit,
        expected_lifetime_months=1.0 / churn,
    )


@dataclass(frozen=True)
class CohortRetentionResult:
    revenue_retention_rates: tuple[float, ...]  # rev_t / rev_0
    period_over_period_retention: tuple[float, ...]  # rev_t / rev_{t-1}
    revenue_decay_rates: tuple[float, ...]  # 1 - retention_t
    average_period_retention: float  # geometric mean of period-over-period retention
    final_retention: float
    half_life_periods: float | None  # None unless average retention is in (0, 1)
    logo_retention_rates: tuple[float, ...] | None = None
    logo_decay_rates: tuple[float, ...] | None = None


def analyze_cohort_retention(
    cohort_revenues: Sequence[float], *, cohort_logos: Sequence[float] | None = None
) -> CohortRetentionResult:
    """Retention curve of one cohort; ``cohort_revenues[0]`` is the initial period."""
    revs = [_require_finite("cohort_revenues[i]", v) for v in cohort_revenues]
    if len(revs) < 2:
        raise ValueError("cohort_revenues needs at least 2 periods")
    if revs[0] <= 0:
        raise ValueError("initial cohort revenue must be > 0")
    if any(v < 0 for v in revs):
        raise ValueError("cohort revenues must be >= 0")
    rates = tuple(v / revs[0] for v in revs)
    pop = tuple((revs[i] / revs[i - 1]) if revs[i - 1] > 0 else 0.0 for i in range(1, len(revs)))
    n = len(revs) - 1
    avg = (revs[-1] / revs[0]) ** (1.0 / n)
    half_life = math.log(0.5) / math.log(avg) if 0.0 < avg < 1.0 else None
    logos = logo_decay = None
    if cohort_logos is not None:
        lg = [_require_finite("cohort_logos[i]", v) for v in cohort_logos]
        if len(lg) != len(revs) or lg[0] <= 0 or any(v < 0 for v in lg):
            raise ValueError("cohort_logos must match cohort_revenues length, start > 0, be >= 0")
        logos = tuple(v / lg[0] for v in lg)
        logo_decay = tuple(1.0 - v for v in logos)
    return CohortRetentionResult(
        revenue_retention_rates=rates,
        period_over_period_retention=pop,
        revenue_decay_rates=tuple(1.0 - r for r in rates),
        average_period_retention=avg,
        final_retention=rates[-1],
        half_life_periods=half_life,
        logo_retention_rates=logos,
        logo_decay_rates=logo_decay,
    )


@dataclass(frozen=True)
class NetDollarRetentionResult:
    ndr: float
    gdr: float
    net_expansion_rate: float  # (expansion - contraction - churn) / starting ARR == ndr - 1
    expansion_rate: float
    contraction_rate: float
    churn_rate: float


def compute_net_dollar_retention(
    starting_arr: float, expansion_arr: float, contraction_arr: float, churned_arr: float
) -> NetDollarRetentionResult:
    start = _require_finite("starting_arr", starting_arr)
    exp = _require_finite("expansion_arr", expansion_arr)
    con = _require_finite("contraction_arr", contraction_arr)
    chu = _require_finite("churned_arr", churned_arr)
    if start <= 0:
        raise ValueError("starting_arr must be > 0")
    if min(exp, con, chu) < 0:
        raise ValueError("expansion/contraction/churn must be >= 0")
    if con + chu > start * (1 + 1e-12):
        raise ValueError("contraction + churn cannot exceed starting ARR")
    return NetDollarRetentionResult(
        ndr=(start + exp - con - chu) / start,
        gdr=max(0.0, (start - con - chu) / start),
        net_expansion_rate=(exp - con - chu) / start,
        expansion_rate=exp / start,
        contraction_rate=con / start,
        churn_rate=chu / start,
    )


@dataclass(frozen=True)
class RuleOf40Result:
    score: float
    passes_rule_of_40: bool
    band: str


def compute_rule_of_40(revenue_growth_pct: float, fcf_margin_pct: float) -> RuleOf40Result:
    """Both inputs in percentage points (e.g. 30.0 == 30%)."""
    score = _require_finite("revenue_growth_pct", revenue_growth_pct) + _require_finite(
        "fcf_margin_pct", fcf_margin_pct
    )
    if score >= 60.0:
        band = "elite"
    elif score >= 40.0:
        band = "healthy"
    elif score >= 20.0:
        band = "needs_improvement"
    else:
        band = "distressed"
    return RuleOf40Result(score=score, passes_rule_of_40=score >= 40.0, band=band)


# =========================================================================== #
# Corporate valuation                                                          #
# =========================================================================== #
def compute_capm_cost_of_equity(risk_free_rate: float, beta: float, equity_risk_premium: float) -> float:
    return (
        _require_finite("risk_free_rate", risk_free_rate)
        + _require_finite("beta", beta) * _require_finite("equity_risk_premium", equity_risk_premium)
    )


@dataclass(frozen=True)
class WACCResult:
    wacc: float
    equity_weight: float
    debt_weight: float
    after_tax_cost_of_debt: float


def compute_wacc(
    equity_value: float, debt_value: float, cost_of_equity: float, cost_of_debt: float, tax_rate: float
) -> WACCResult:
    e = _require_finite("equity_value", equity_value)
    d = _require_finite("debt_value", debt_value)
    ke = _require_finite("cost_of_equity", cost_of_equity)
    kd = _require_finite("cost_of_debt", cost_of_debt)
    t = _require_finite("tax_rate", tax_rate)
    if e < 0 or d < 0:
        raise ValueError("equity_value and debt_value must be >= 0")
    if e + d <= 0:
        raise ValueError("equity_value + debt_value must be > 0")
    if not 0.0 <= t <= 1.0:
        raise ValueError("tax_rate must be in [0, 1]")
    we, wd = e / (e + d), d / (e + d)
    after_tax = kd * (1.0 - t)
    return WACCResult(wacc=we * ke + wd * after_tax, equity_weight=we, debt_weight=wd, after_tax_cost_of_debt=after_tax)


def compute_npv(rate: float, cash_flows: Sequence[float]) -> float:
    """``sum(cf_t / (1 + rate)^t)`` with ``t`` starting at 0 (cash_flows[0] undiscounted)."""
    r = _require_finite("rate", rate)
    if r <= -1.0:
        raise ValueError("rate must be > -1.0")
    cfs = [_require_finite("cash_flow", c) for c in cash_flows]
    if not cfs:
        raise ValueError("cash_flows must be non-empty")
    return sum(cf / (1.0 + r) ** t for t, cf in enumerate(cfs))


@dataclass(frozen=True)
class IRRResult:
    irr: float
    npv_at_irr: float
    iterations: int
    converged: bool
    sign_changes: int
    multiple_sign_changes: bool


def _count_sign_changes(cash_flows: Sequence[float]) -> int:
    signs = [1 if c > 0 else -1 for c in cash_flows if c != 0]
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def _npv_and_slope(rate: float, cfs: Sequence[float]) -> tuple[float, float]:
    base = 1.0 + rate
    log_base = math.log(base)
    val = slope = 0.0
    for t, cf in enumerate(cfs):
        disc = math.exp(min(700.0, -t * log_base))  # clamp: avoids overflow near rate -> -1
        val += cf * disc
        if t:
            slope -= t * cf * disc / base
    return val, slope


def compute_irr(cash_flows: Sequence[float], *, tol: float = 1e-10, max_iter: int = 200) -> IRRResult:
    """Safeguarded IRR: grid bracketing + Newton steps that fall back to bisection.

    With several sign changes there may be several IRRs; the root nearest 0% is returned and
    ``multiple_sign_changes`` is flagged so callers know the answer is not unique.
    """
    cfs = [_require_finite("cash_flow", c) for c in cash_flows]
    if not any(c > 0 for c in cfs) or not any(c < 0 for c in cfs):
        raise ValueError("cash_flows need at least one positive and one negative value")
    if tol <= 0 or max_iter < 1:
        raise ValueError("tol must be > 0 and max_iter >= 1")
    changes = _count_sign_changes(cfs)
    lower, upper = -0.999999, 1.0e6
    grid = sorted(
        {lower, -0.99999, -0.9999, -0.999, -0.99}
        | {-0.98 + 0.02 * i for i in range(0, 150)}  # -0.98 .. 2.0
        | {2.0 * 1.15**i for i in range(1, 80) if 2.0 * 1.15**i < upper}
        | {upper}
    )
    scale = max(1.0, max(abs(c) for c in cfs))
    vals = [_npv_and_slope(r, cfs)[0] for r in grid]
    brackets: list[tuple[float, float]] = []
    for i, (r, v) in enumerate(zip(grid, vals)):
        if v == 0.0:
            brackets.append((r, r))
        elif i + 1 < len(grid) and vals[i] * vals[i + 1] < 0:
            brackets.append((r, grid[i + 1]))
    if not brackets:
        raise ValueError("no IRR exists in (-0.999999, 1e6) for these cash flows")
    lo, hi = min(brackets, key=lambda b: abs((b[0] + b[1]) / 2.0))
    iters = 0
    if lo == hi:
        root = lo
    else:
        f_lo = _npv_and_slope(lo, cfs)[0]
        root = 0.5 * (lo + hi)
        for iters in range(1, max_iter + 1):
            f, df = _npv_and_slope(root, cfs)
            if abs(f) <= tol or (hi - lo) <= 1e-15 * max(1.0, abs(root)):
                break
            if f * f_lo < 0:
                hi = root
            else:
                lo, f_lo = root, f
            step_ok = df != 0.0
            cand = root - f / df if step_ok else 0.0
            root = cand if step_ok and lo < cand < hi else 0.5 * (lo + hi)
    npv_at = _npv_and_slope(root, cfs)[0]
    converged = abs(npv_at) < 1e-7 * scale
    return IRRResult(
        irr=root,
        npv_at_irr=npv_at,
        iterations=iters,
        converged=converged,
        sign_changes=changes,
        multiple_sign_changes=changes > 1,
    )


@dataclass(frozen=True)
class DCFValuation:
    pv_explicit_fcfs: tuple[float, ...]
    sum_pv_explicit: float
    terminal_value: float
    pv_terminal_value: float
    enterprise_value: float
    equity_value: float
    implied_share_price: float | None
    terminal_value_share_of_ev: float | None


def compute_dcf_valuation(
    projected_fcfs: Sequence[float],
    wacc: float,
    terminal_growth: float,
    *,
    net_debt: float = 0.0,
    diluted_shares: float | None = None,
) -> DCFValuation:
    fcfs = [_require_finite("fcf", f) for f in projected_fcfs]
    w = _require_finite("wacc", wacc)
    g = _require_finite("terminal_growth", terminal_growth)
    nd = _require_finite("net_debt", net_debt)
    if not fcfs:
        raise ValueError("projected_fcfs must be non-empty")
    if w <= g:
        raise ValueError("wacc must be > terminal_growth (Gordon Growth is undefined otherwise)")
    if w <= -1.0:
        raise ValueError("wacc must be > -1")
    if diluted_shares is not None and not (_require_finite("diluted_shares", diluted_shares) > 0):
        raise ValueError("diluted_shares must be > 0")
    pvs = tuple(f / (1.0 + w) ** (t + 1) for t, f in enumerate(fcfs))
    tv = fcfs[-1] * (1.0 + g) / (w - g)
    pv_tv = tv / (1.0 + w) ** len(fcfs)
    ev = sum(pvs) + pv_tv
    eq = ev - nd
    return DCFValuation(
        pv_explicit_fcfs=pvs,
        sum_pv_explicit=sum(pvs),
        terminal_value=tv,
        pv_terminal_value=pv_tv,
        enterprise_value=ev,
        equity_value=eq,
        implied_share_price=(eq / diluted_shares) if diluted_shares is not None else None,
        terminal_value_share_of_ev=(pv_tv / ev) if ev != 0 else None,
    )


@dataclass(frozen=True)
class DCFSensitivityTable:
    """Rows index ``wacc_values``; columns index ``terminal_growth_values``."""

    wacc_values: tuple[float, ...]
    terminal_growth_values: tuple[float, ...]
    enterprise_values: tuple[tuple[float | None, ...], ...]
    equity_values: tuple[tuple[float | None, ...], ...]
    invalid_cells: tuple[tuple[int, int], ...]  # (row, col) where wacc <= g


def build_dcf_sensitivity_table(
    projected_fcfs: Sequence[float],
    wacc_values: Sequence[float],
    terminal_growth_values: Sequence[float],
    *,
    net_debt: float = 0.0,
) -> DCFSensitivityTable:
    ws = [_require_finite("wacc", w) for w in wacc_values]
    gs = [_require_finite("g", g) for g in terminal_growth_values]
    if not ws or not gs:
        raise ValueError("wacc_values and terminal_growth_values must be non-empty")
    ev_rows: list[tuple[float | None, ...]] = []
    eq_rows: list[tuple[float | None, ...]] = []
    invalid: list[tuple[int, int]] = []
    for i, w in enumerate(ws):
        evs: list[float | None] = []
        eqs: list[float | None] = []
        for j, g in enumerate(gs):
            if w <= g or w <= -1.0:
                evs.append(None)
                eqs.append(None)
                invalid.append((i, j))
            else:
                v = compute_dcf_valuation(projected_fcfs, w, g, net_debt=net_debt)
                evs.append(v.enterprise_value)
                eqs.append(v.equity_value)
        ev_rows.append(tuple(evs))
        eq_rows.append(tuple(eqs))
    return DCFSensitivityTable(tuple(ws), tuple(gs), tuple(ev_rows), tuple(eq_rows), tuple(invalid))


# =========================================================================== #
# Operations: Erlang-C (M/M/c)                                                 #
# =========================================================================== #
@dataclass(frozen=True)
class ErlangCResult:
    arrival_rate: float
    service_rate: float
    servers: int
    offered_load: float
    utilization: float
    p_wait: float
    expected_wait_queue: float
    expected_time_in_system: float
    expected_queue_length: float
    expected_in_system: float
    service_level: float
    target_wait_time: float


def compute_erlang_c(
    arrival_rate: float, service_rate: float, servers: int, *, target_wait_time: float = 0.0
) -> ErlangCResult:
    """M/M/c queue. P(wait) comes from the Erlang-B recursion, so ``c`` in the thousands is safe."""
    lam = _require_finite("arrival_rate", arrival_rate)
    mu = _require_finite("service_rate", service_rate)
    twt = _require_finite("target_wait_time", target_wait_time)
    if isinstance(servers, bool) or not isinstance(servers, int) or servers < 1:
        raise ValueError("servers must be an integer >= 1")
    if lam < 0:
        raise ValueError("arrival_rate must be >= 0")
    if mu <= 0:
        raise ValueError("service_rate must be > 0")
    if twt < 0:
        raise ValueError("target_wait_time must be >= 0")
    a = lam / mu
    rho = a / servers
    if rho >= 1.0:
        raise ValueError(f"unstable queue: utilization rho={rho:.6f} >= 1")
    b = 1.0  # Erlang-B blocking probability, B(0, a) = 1
    for k in range(1, servers + 1):
        b = a * b / (k + a * b)
    p_wait = b / (1.0 - rho * (1.0 - b))
    drain = servers * mu - lam  # > 0 by stability
    wq = p_wait / drain
    w = wq + 1.0 / mu
    sl = 1.0 - p_wait * math.exp(-drain * twt)
    return ErlangCResult(
        arrival_rate=lam,
        service_rate=mu,
        servers=servers,
        offered_load=a,
        utilization=rho,
        p_wait=p_wait,
        expected_wait_queue=wq,
        expected_time_in_system=w,
        expected_queue_length=lam * wq,
        expected_in_system=lam * w,
        service_level=min(1.0, max(0.0, sl)),
        target_wait_time=twt,
    )


def solve_erlang_c_staffing(
    arrival_rate: float,
    service_rate: float,
    target_service_level: float,
    target_wait_time: float,
    *,
    max_servers: int = 1000,
) -> int:
    """Smallest server count with ``P(Wait <= target_wait_time) >= target_service_level``."""
    lam = _require_finite("arrival_rate", arrival_rate)
    mu = _require_finite("service_rate", service_rate)
    if not 0.0 < target_service_level <= 1.0:
        raise ValueError("target_service_level must be in (0, 1]")
    if lam < 0 or mu <= 0:
        raise ValueError("arrival_rate must be >= 0 and service_rate > 0")
    if max_servers < 1:
        raise ValueError("max_servers must be >= 1")
    start = int(math.floor(lam / mu)) + 1  # smallest c with rho < 1
    for c in range(max(1, start), max_servers + 1):
        res = compute_erlang_c(lam, mu, c, target_wait_time=target_wait_time)
        if res.service_level >= target_service_level - 1e-12:
            return c
    raise ValueError(f"target service level not reachable with <= {max_servers} servers")


# =========================================================================== #
# Growth analytics: A/B testing                                                #
# =========================================================================== #
def normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


_ACKLAM_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
             1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
_ACKLAM_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
             6.680131188771972e01, -1.328068155288572e01)
_ACKLAM_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
             -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
_ACKLAM_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
             3.754408661907416e00)


def inverse_normal_cdf(p: float) -> float:
    """Acklam's rational approximation plus one Halley refinement (error ~1e-15)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a, b, c, d = _ACKLAM_A, _ACKLAM_B, _ACKLAM_C, _ACKLAM_D
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= 1.0 - p_low:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    e = normal_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


_SPENDING_METHODS = ("none", "obrien_fleming", "pocock", "bonferroni")


@dataclass(frozen=True)
class ABTestResult:
    p_control: float
    p_treatment: float
    absolute_lift: float
    relative_lift: float | None
    z_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float
    effective_alpha: float
    statistically_significant: bool
    alpha_spending_method: str
    planned_peeks: int
    current_peek: int
    obrien_fleming_alpha: float
    significant_after_adjustment: bool  # significance at the O'Brien-Fleming threshold
    peeking_warning: str | None


def analyze_ab_test(
    control_conversions: int,
    control_total: int,
    treatment_conversions: int,
    treatment_total: int,
    *,
    alpha: float = 0.05,
    planned_peeks: int = 1,
    current_peek: int = 1,
    alpha_spending_method: str = "none",
) -> ABTestResult:
    """Pooled two-proportion z-test with a sequential-peeking guard.

    * ``"none"`` with several peeks: ``effective_alpha == alpha`` (what the caller asked for) but
      ``peeking_warning`` is set and ``obrien_fleming_alpha`` / ``significant_after_adjustment``
      show what a corrected analysis would conclude.
    * ``"obrien_fleming"``: ``effective_alpha = 2 * (1 - Phi(z_{alpha/2} / sqrt(t)))``,
      ``t = current_peek / planned_peeks``.
    * ``"pocock"`` / ``"bonferroni"``: conservative constant threshold ``alpha / planned_peeks``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if alpha_spending_method not in _SPENDING_METHODS:
        raise ValueError(f"alpha_spending_method must be one of {_SPENDING_METHODS}")
    if planned_peeks < 1 or current_peek < 1 or current_peek > planned_peeks:
        raise ValueError("require 1 <= current_peek <= planned_peeks")
    for name, x, n in (("control", control_conversions, control_total), ("treatment", treatment_conversions, treatment_total)):
        if n <= 0 or x < 0 or x > n:
            raise ValueError(f"{name}: need total > 0 and 0 <= conversions <= total")
    n1, n2 = float(control_total), float(treatment_total)
    p1, p2 = control_conversions / n1, treatment_conversions / n2
    diff = p2 - p1
    pooled = (control_conversions + treatment_conversions) / (n1 + n2)
    se_pooled = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    z = diff / se_pooled if se_pooled > 0 else 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2.0)) if se_pooled > 0 else 1.0
    se_unpooled = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    zc = inverse_normal_cdf(1.0 - alpha / 2.0)
    t = current_peek / planned_peeks
    obf = 2.0 * (1.0 - normal_cdf(zc / math.sqrt(t)))
    peeking = planned_peeks > 1 or current_peek > 1
    warning = None
    if alpha_spending_method == "obrien_fleming":
        eff = obf
    elif alpha_spending_method in ("pocock", "bonferroni"):
        eff = alpha / planned_peeks
    else:
        eff = alpha
        if peeking:
            warning = (
                f"Repeated looks (peek {current_peek} of {planned_peeks}) with no alpha spending inflate "
                f"the Type-I error rate above the nominal {alpha}. Use alpha_spending_method="
                f"'obrien_fleming' (threshold {obf:.6g}) or 'pocock'."
            )
    return ABTestResult(
        p_control=p1,
        p_treatment=p2,
        absolute_lift=diff,
        relative_lift=(diff / p1) if p1 > 0 else None,
        z_stat=z,
        p_value=p_value,
        ci_low=diff - zc * se_unpooled,
        ci_high=diff + zc * se_unpooled,
        alpha=alpha,
        effective_alpha=eff,
        statistically_significant=p_value < eff,
        alpha_spending_method=alpha_spending_method,
        planned_peeks=planned_peeks,
        current_peek=current_peek,
        obrien_fleming_alpha=obf,
        significant_after_adjustment=p_value < obf,
        peeking_warning=warning,
    )


def compute_ab_sample_size(
    baseline_rate: float, mde_absolute: float, *, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Per-arm sample size for a two-sided two-proportion test (integer ceiling)."""
    p1 = _require_finite("baseline_rate", baseline_rate)
    delta = _require_finite("mde_absolute", mde_absolute)
    if not 0.0 < p1 < 1.0:
        raise ValueError("baseline_rate must be in (0, 1)")
    if delta == 0.0:
        raise ValueError("mde_absolute must be non-zero")
    p2 = p1 + delta
    if not 0.0 < p2 < 1.0:
        raise ValueError("baseline_rate + mde_absolute must be in (0, 1)")
    if not (0.0 < alpha < 1.0 and 0.0 < power < 1.0):
        raise ValueError("alpha and power must be in (0, 1)")
    z_a = inverse_normal_cdf(1.0 - alpha / 2.0)
    z_b = inverse_normal_cdf(power)
    pbar = 0.5 * (p1 + p2)
    num = z_a * math.sqrt(2.0 * pbar * (1.0 - pbar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return int(math.ceil(num * num / (delta * delta) - 1e-12))


# =========================================================================== #
# Manifest, horizontal export, Business-Comp-10                                #
# =========================================================================== #
def build_business_manifest(storage_root: str = DEFAULT_STORAGE_ROOT, *, created_at_et: str | None = None) -> Any:
    return _assemble_manifest(
        ontology={
            "concepts": ["customer", "cohort", "cash_flow", "firm", "queue", "experiment", "metric", "strategy"],
            "relations": ["serves", "optimises", "competes_with", "retains", "discounts", "queues_for"],
            "entities": ["customer", "cohort", "cash_flow", "firm", "queue", "experiment"],
            "metrics": ["ltv", "cac", "ndr", "gdr", "wacc", "npv", "irr", "ev", "p_wait"],
            "subdomains": ["saas_unit_economics", "corporate_valuation", "operations", "growth_analytics"],
        },
        shared_capabilities=["numeric_validation", "deterministic_digest", "et_timestamps"],
        specialist_capabilities=[
            "compute_saas_unit_economics", "analyze_cohort_retention", "compute_net_dollar_retention",
            "compute_rule_of_40", "compute_wacc", "compute_npv", "compute_irr", "compute_dcf_valuation",
            "build_dcf_sensitivity_table", "compute_erlang_c", "solve_erlang_c_staffing",
            "analyze_ab_test", "compute_ab_sample_size",
        ],
        data_sources=[{"name": "caller_supplied_financials", "kind": "in_memory", "network": False}],
        math_engines=["closed_form_finance", "safeguarded_newton_bisection", "erlang_b_recursion", "normal_cdf_erfc"],
        simulators=["dcf_sensitivity_grid", "mmc_queue"],
        verification_gates=["Business-Comp-10", "irr_npv_residual_1e-7", "gordon_growth_wacc_gt_g", "erlang_stability_rho_lt_1"],
        benchmarks=[BENCHMARK_NAME],
        portability={"python": ">=3.10", "dependencies": ["stdlib"], "network": False},
        contribution_policy={"requires_tests": True, "requires_verification_gate": True, "secrets_in_artifacts": False},
        storage_root=storage_root,
        created_at_et=created_at_et,
    )


def export_horizontal_capabilities(*, published_at_et: str | None = None) -> list[Any]:
    return _assemble_assets(
        [
            {"name": "saas_unit_economics", "kind": "math_solver", "entrypoint": "compute_saas_unit_economics",
             "description": "LTV, CAC, LTV/CAC and margin-adjusted payback.", "tags": ["finance", "saas"]},
            {"name": "irr_solver", "kind": "math_solver", "entrypoint": "compute_irr",
             "description": "Safeguarded IRR with multiple-sign-change detection.", "tags": ["finance", "valuation"]},
            {"name": "dcf_valuation", "kind": "math_solver", "entrypoint": "compute_dcf_valuation",
             "description": "Gordon-growth DCF with enforced WACC > g and sensitivity grid.", "tags": ["finance", "valuation"]},
            {"name": "erlang_c_queueing", "kind": "math_solver", "entrypoint": "compute_erlang_c",
             "description": "Overflow-safe M/M/c queueing and staffing solver.", "tags": ["operations", "queueing"]},
            {"name": "ab_test_guarded", "kind": "statistical_test", "entrypoint": "analyze_ab_test",
             "description": "Two-proportion z-test with sequential-peeking alpha-spending guard.", "tags": ["growth", "statistics"]},
        ],
        published_at_et,
    )


def run_business_comp_10() -> CompReport:
    """Ten self-verifying quantitative cases; each is checked against an independent derivation."""

    def c1():
        r = compute_saas_unit_economics(100.0, 0.8, 0.02, 50_000.0, 100.0)
        return (_close(r.ltv, 4000.0) and _close(r.cac, 500.0) and _close(r.ltv_to_cac, 8.0)
                and _close(r.cac_payback_months, 6.25)), {"ltv": r.ltv, "cac": r.cac}

    def c2():
        r = compute_saas_unit_economics(100.0, 0.8, 0.02, 1.0, 1.0, monthly_discount_rate=0.01)
        return _close(r.discounted_ltv, 80.0 / 0.03), {"discounted_ltv": r.discounted_ltv}

    def c3():
        r = compute_net_dollar_retention(1000.0, 200.0, 50.0, 100.0)
        return _close(r.ndr, 1.05) and _close(r.gdr, 0.85) and _close(r.net_expansion_rate, 0.05), {"ndr": r.ndr}

    def c4():
        w = compute_wacc(600.0, 400.0, 0.10, 0.05, 0.25)
        return _close(w.wacc, 0.6 * 0.10 + 0.4 * 0.05 * 0.75), {"wacc": w.wacc}

    def c5():
        v = compute_npv(0.10, [-100.0, 60.0, 60.0])
        return _close(v, -100 + 60 / 1.1 + 60 / 1.21), {"npv": v}

    def c6():
        cfs = [-1000.0, 300.0, 400.0, 500.0]
        r = compute_irr(cfs)
        return r.converged and abs(compute_npv(r.irr, cfs)) < 1e-7 and not r.multiple_sign_changes, {"irr": r.irr}

    def c7():
        r = compute_dcf_valuation([100.0] * 5, 0.10, 0.0)
        # perpetuity of 100 at 10% is exactly 1000
        return _close(r.enterprise_value, 1000.0), {"ev": r.enterprise_value}

    def c8():
        r = compute_erlang_c(2.0, 1.0, 3)  # a=2, c=3: textbook P(wait)=4/9
        return (_close(r.p_wait, 4.0 / 9.0) and _close(r.expected_queue_length, r.arrival_rate * r.expected_wait_queue),
                {"p_wait": r.p_wait})

    def c9():
        r = analyze_ab_test(200, 1000, 260, 1000)
        return (r.statistically_significant and r.ci_low < r.absolute_lift < r.ci_high
                and abs(r.p_value - math.erfc(abs(r.z_stat) / math.sqrt(2))) < 1e-15), {"z": r.z_stat}

    def c10():
        n = compute_ab_sample_size(0.10, 0.02)
        return n == 3841 or abs(n - 3841) <= 5, {"n_per_arm": n}

    cases = [
        _run_case("B01", "LTV/CAC/payback", c1), _run_case("B02", "Discounted LTV", c2),
        _run_case("B03", "NDR/GDR", c3), _run_case("B04", "WACC", c4), _run_case("B05", "NPV", c5),
        _run_case("B06", "IRR round-trip", c6), _run_case("B07", "DCF perpetuity", c7),
        _run_case("B08", "Erlang-C textbook", c8), _run_case("B09", "A/B z-test", c9),
        _run_case("B10", "A/B sample size", c10),
    ]
    return CompReport(**_summarize("Business-Comp-10", cases))
