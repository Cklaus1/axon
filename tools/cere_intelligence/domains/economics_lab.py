"""Economics Lab: micro/macro equilibria, econometrics & causal inference, game theory.

Standard library + numpy only. Heavy artefacts default to the UGREEN NAS library.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, IntEnum
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

try:  # Optional: a parallel PR owns the shared SDK. Labs work standalone without it.
    from tools.cere_intelligence.domains import domain_sdk
except ImportError:  # pragma: no cover - depends on whether the SDK has landed
    domain_sdk = None  # type: ignore[assignment]

DOMAIN_ID = "economics"
DEFAULT_STORAGE_ROOT = "/mnt/nas/Models/cere-intelligence-library/domains/economics"
LAB_VERSION = "1.0.0"
PARENT_DOMAIN: str | None = None  # top-level canonical domain (see domain_sdk.CANONICAL_20_DOMAINS)
BENCHMARK_NAME = "Econ-Comp-10"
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

import numpy as np


def _pos(name: str, v: float) -> float:
    v = _require_finite(name, v)
    if v <= 0:
        raise ValueError(f"{name} must be > 0")
    return v


# =========================================================================== #
# Microeconomics                                                               #
# =========================================================================== #
@dataclass(frozen=True)
class LinearMarket:
    """Q_d(P) = a - b*P (b > 0);  Q_s(P) = c + d*P (d > 0)."""

    demand_intercept: float
    demand_slope: float
    supply_intercept: float
    supply_slope: float

    def __post_init__(self) -> None:
        for n in ("demand_intercept", "demand_slope", "supply_intercept", "supply_slope"):
            _require_finite(n, getattr(self, n))
        if self.demand_slope <= 0 or self.supply_slope <= 0:
            raise ValueError("demand_slope and supply_slope must be > 0")


@dataclass(frozen=True)
class LinearMarketResult:
    price: float
    quantity: float
    demand_elasticity: float
    supply_elasticity: float
    consumer_surplus: float
    producer_surplus: float
    total_surplus: float
    per_unit_tax: float
    quantity_after_tax: float
    buyer_price: float
    seller_price: float
    buyer_share: float
    seller_share: float
    tax_revenue: float
    consumer_surplus_after_tax: float
    producer_surplus_after_tax: float
    deadweight_loss: float
    surplus_identity_residual: float
    prohibitive_tax: bool


def solve_linear_market_equilibrium(market: LinearMarket, *, per_unit_tax: float = 0.0) -> LinearMarketResult:
    a, b, c, d = market.demand_intercept, market.demand_slope, market.supply_intercept, market.supply_slope
    tau = _require_finite("per_unit_tax", per_unit_tax)
    if tau < 0:
        raise ValueError("per_unit_tax must be >= 0")
    p_star = (a - c) / (b + d)
    q_star = a - b * p_star
    if q_star <= 0 or p_star <= 0:
        raise ValueError("market has no positive-quantity equilibrium")
    eps_d = -b * p_star / q_star
    eps_s = d * p_star / q_star
    # Surplus: demand choke price a/b, supply reservation (zero-quantity) price -c/d (may be negative).
    p_choke, p_supply0 = a / b, -c / d
    cs0 = 0.5 * (p_choke - p_star) * q_star
    ps0 = 0.5 * (p_star - p_supply0) * q_star
    # Post-tax: Q_d(P_b) = Q_s(P_b - tau)  =>  P_b = (a - c + d*tau)/(b + d)
    p_b = (a - c + d * tau) / (b + d)
    q_t = a - b * p_b
    prohibitive = q_t <= 0
    if prohibitive:
        q_t = 0.0
        # Tax wedge exceeds the maximum gap between demand and supply prices.
        p_b, p_s = p_choke, p_supply0 if tau > 0 else p_star
    else:
        p_s = p_b - tau
    cs_t = 0.5 * (p_choke - p_b) * q_t
    ps_t = 0.5 * (p_s - p_supply0) * q_t
    revenue = tau * q_t
    dwl = 0.5 * tau * (q_star - q_t) if not prohibitive else 0.5 * (p_choke - p_supply0) * q_star
    if prohibitive:  # triangle between curves up to Q*: total surplus is entirely lost
        dwl = cs0 + ps0
        cs_t = ps_t = revenue = 0.0
    residual = abs((cs0 + ps0) - (cs_t + ps_t + revenue + dwl))
    return LinearMarketResult(
        price=p_star, quantity=q_star, demand_elasticity=eps_d, supply_elasticity=eps_s,
        consumer_surplus=cs0, producer_surplus=ps0, total_surplus=cs0 + ps0,
        per_unit_tax=tau, quantity_after_tax=q_t, buyer_price=p_b, seller_price=p_s,
        buyer_share=d / (b + d), seller_share=b / (b + d), tax_revenue=revenue,
        consumer_surplus_after_tax=cs_t, producer_surplus_after_tax=ps_t,
        deadweight_loss=dwl, surplus_identity_residual=residual, prohibitive_tax=prohibitive,
    )


@dataclass(frozen=True)
class CESEquilibriumResult:
    price: float
    quantity: float
    per_unit_tax: float
    buyer_price: float
    seller_price: float
    quantity_after_tax: float
    tax_revenue: float
    deadweight_loss: float
    buyer_share: float
    seller_share: float
    residual: float


def _simpson(f: Callable[[float], float], lo: float, hi: float, n: int = 2000) -> float:
    if hi <= lo:
        return 0.0
    h = (hi - lo) / n
    s = f(lo) + f(hi)
    s += 4.0 * sum(f(lo + (2 * i - 1) * h) for i in range(1, n // 2 + 1))
    s += 2.0 * sum(f(lo + 2 * i * h) for i in range(1, n // 2))
    return s * h / 3.0


def solve_ces_equilibrium(
    demand_scale: float, demand_elasticity: float, supply_scale: float, supply_elasticity: float,
    *, per_unit_tax: float = 0.0,
) -> CESEquilibriumResult:
    """Q_d = A P^-eta, Q_s = B P^gamma. Tax solved by bracketed bisection on the seller price."""
    A, eta = _pos("demand_scale", demand_scale), _pos("demand_elasticity", demand_elasticity)
    B, gam = _pos("supply_scale", supply_scale), _pos("supply_elasticity", supply_elasticity)
    tau = _require_finite("per_unit_tax", per_unit_tax)
    if tau < 0:
        raise ValueError("per_unit_tax must be >= 0")
    p_star = (A / B) ** (1.0 / (eta + gam))
    q_star = A * p_star ** (-eta)
    if tau == 0.0:
        p_s = p_b = p_star
    else:
        def excess(ps: float) -> float:  # demand at buyer price minus supply, decreasing in ps
            return A * (ps + tau) ** (-eta) - B * ps**gam

        lo, hi = 0.0, p_star  # seller price lies in (0, P*)
        lo = p_star * 1e-12
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            if excess(mid) > 0:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-13 * max(1.0, p_star):
                break
        p_s = 0.5 * (lo + hi)
        p_b = p_s + tau
    q_t = B * p_s**gam
    # DWL = integral of (inverse demand - inverse supply) over [Q_t, Q*]
    def gap(q: float) -> float:
        return (A / q) ** (1.0 / eta) - (q / B) ** (1.0 / gam) if q > 0 else 0.0

    dwl = _simpson(gap, q_t, q_star) if tau > 0 else 0.0
    d_buyer = p_b - p_star
    return CESEquilibriumResult(
        price=p_star, quantity=q_star, per_unit_tax=tau, buyer_price=p_b, seller_price=p_s,
        quantity_after_tax=q_t, tax_revenue=tau * q_t, deadweight_loss=dwl,
        buyer_share=(d_buyer / tau) if tau > 0 else gam / (eta + gam),
        seller_share=((p_star - p_s) / tau) if tau > 0 else eta / (eta + gam),
        residual=abs(A * p_b ** (-eta) - B * p_s**gam),
    )


# =========================================================================== #
# Macroeconomics                                                               #
# =========================================================================== #
@dataclass(frozen=True)
class SolowResult:
    k_star: float
    y_star: float
    c_star: float
    s_gold: float
    k_gold: float
    y_gold: float
    c_gold: float
    dynamically_inefficient: bool


def solve_solow_swan(
    savings_rate: float, population_growth: float, tech_growth: float, depreciation: float,
    capital_share: float, *, tfp: float = 1.0,
) -> SolowResult:
    s = _require_finite("savings_rate", savings_rate)
    alpha = _require_finite("capital_share", capital_share)
    n, g, delta = (_require_finite("population_growth", population_growth), _require_finite("tech_growth", tech_growth),
                   _require_finite("depreciation", depreciation))
    A = _pos("tfp", tfp)
    if not 0 < s < 1:
        raise ValueError("savings_rate must be in (0, 1)")
    if not 0 < alpha < 1:
        raise ValueError("capital_share must be in (0, 1)")
    if n + g + delta <= 0:
        raise ValueError("population_growth + tech_growth + depreciation must be > 0")
    eff = n + g + delta
    e = 1.0 / (1.0 - alpha)
    k = (s * A / eff) ** e
    y = A * k**alpha
    kg = (alpha * A / eff) ** e
    yg = A * kg**alpha
    return SolowResult(k, y, (1 - s) * y, alpha, kg, yg, (1 - alpha) * yg, s > alpha)


@dataclass(frozen=True)
class ISLMResult:
    y_star: float
    r_star: float
    consumption: float
    investment: float
    fiscal_multiplier: float
    monetary_multiplier: float
    simple_keynesian_multiplier: float
    crowding_out_ratio: float


def solve_is_lm(
    c0: float, c1: float, i0: float, i1: float, government_spending: float, taxes: float,
    real_money_supply: float, money_demand_y: float, money_demand_r: float,
) -> ISLMResult:
    """IS: (1-c1)Y + i1 r = c0 - c1 T + i0 + G  (investment I = i0 - i1 r);  LM: kY - h r = M/P."""
    vals = [_require_finite(n, v) for n, v in (
        ("c0", c0), ("c1", c1), ("i0", i0), ("i1", i1), ("G", government_spending), ("T", taxes),
        ("M/P", real_money_supply), ("k", money_demand_y), ("h", money_demand_r))]
    c0, c1, i0, i1, G, T, m, k, h = vals
    if not 0 <= c1 < 1:
        raise ValueError("c1 must be in [0, 1)")
    if i1 <= 0 or k <= 0 or h <= 0:
        raise ValueError("i1, money_demand_y and money_demand_r must be > 0")
    rhs = c0 - c1 * T + i0 + G
    mat = np.array([[1.0 - c1, i1], [k, -h]])
    y, r = np.linalg.solve(mat, np.array([rhs, m]))
    det_term = (1.0 - c1) + i1 * k / h
    fiscal = 1.0 / det_term
    simple = 1.0 / (1.0 - c1)
    return ISLMResult(
        y_star=float(y), r_star=float(r), consumption=c0 + c1 * (float(y) - T), investment=i0 - i1 * float(r),
        fiscal_multiplier=fiscal, monetary_multiplier=(i1 / h) / det_term,
        simple_keynesian_multiplier=simple, crowding_out_ratio=1.0 - fiscal / simple,
    )


@dataclass(frozen=True)
class TaylorRuleResult:
    nominal_rate: float
    zlb_clamped_rate: float
    real_policy_rate: float
    at_zero_lower_bound: bool
    satisfies_taylor_principle: bool


def compute_taylor_rule(
    neutral_real_rate: float, inflation: float, target_inflation: float, output_gap: float,
    *, inflation_weight: float = 0.5, output_gap_weight: float = 0.5,
) -> TaylorRuleResult:
    r, pi, pt, gap = (_require_finite("neutral_real_rate", neutral_real_rate), _require_finite("inflation", inflation),
                      _require_finite("target_inflation", target_inflation), _require_finite("output_gap", output_gap))
    a_pi, a_y = _require_finite("inflation_weight", inflation_weight), _require_finite("output_gap_weight", output_gap_weight)
    nominal = r + pi + a_pi * (pi - pt) + a_y * gap
    return TaylorRuleResult(nominal, max(0.0, nominal), nominal - pi, nominal <= 0.0, a_pi > 0.0)


# =========================================================================== #
# Econometrics & causal inference (numpy + stdlib)                             #
# =========================================================================== #
def _p_normal(t: np.ndarray) -> np.ndarray:
    return np.array([math.erfc(abs(float(x)) / math.sqrt(2.0)) for x in np.atleast_1d(t)])


def _as_matrix(X: Any, name: str) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


@dataclass
class OLSResult:
    coefficients: np.ndarray
    feature_names: tuple[str, ...]
    fitted: np.ndarray
    residuals: np.ndarray
    r_squared: float
    adj_r_squared: float
    residual_std_error: float
    std_errors: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    n_obs: int
    n_params: int

    @property
    def beta(self) -> np.ndarray:
        return self.coefficients


def _ols_core(W: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n, k = W.shape
    if n <= k:
        raise ValueError(f"need more observations than parameters (n={n}, k={k})")
    if np.linalg.matrix_rank(W) < k:
        raise ValueError("design matrix is rank deficient (collinear columns)")
    beta, *_ = np.linalg.lstsq(W, y, rcond=None)
    resid = y - W @ beta
    return beta, W @ beta, resid, n - k


def fit_ols(X: Any, y: Any, *, add_intercept: bool = True, feature_names: Sequence[str] | None = None) -> OLSResult:
    Xm = _as_matrix(X, "X")
    yv = np.asarray(y, dtype=float).ravel()
    if Xm.shape[0] != yv.shape[0]:
        raise ValueError("X and y must have the same number of rows")
    if not np.all(np.isfinite(yv)):
        raise ValueError("y must be finite")
    names = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(Xm.shape[1])]
    if len(names) != Xm.shape[1]:
        raise ValueError("feature_names length must match X columns")
    W = np.column_stack([np.ones(len(yv)), Xm]) if add_intercept else Xm
    if add_intercept:
        names = ["intercept"] + names
    beta, fitted, resid, dof = _ols_core(W, yv)
    n, k = W.shape
    sse = float(resid @ resid)
    sigma2 = sse / dof
    cov = sigma2 * np.linalg.inv(W.T @ W)
    se = np.sqrt(np.diag(cov))
    centered = yv - (yv.mean() if add_intercept else 0.0)
    sst = float(centered @ centered)
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    denom = n - (1 if add_intercept else 0)
    adj = 1.0 - (1.0 - r2) * denom / dof if sst > 0 else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / np.where(se > 0, se, 1.0), np.inf)
    return OLSResult(beta, tuple(names), fitted, resid, r2, adj, math.sqrt(sigma2), se, t, _p_normal(t), n, k)


@dataclass
class TwoSLSResult:
    coefficients: np.ndarray
    names: tuple[str, ...]
    std_errors: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    first_stage_f_stats: tuple[float, ...]
    weak_instrument_warning: bool
    sigma2: float
    n_obs: int
    num_endog: int
    num_excluded_instruments: int
    structural_residuals: np.ndarray


def fit_2sls(
    y: Any, X_endog: Any, Z_instruments: Any, X_exog: Any = None, *, add_intercept: bool = True
) -> TwoSLSResult:
    yv = np.asarray(y, dtype=float).ravel()
    En, Z = _as_matrix(X_endog, "X_endog"), _as_matrix(Z_instruments, "Z_instruments")
    n = len(yv)
    Ex = _as_matrix(X_exog, "X_exog") if X_exog is not None else np.empty((n, 0))
    if not (En.shape[0] == Z.shape[0] == Ex.shape[0] == n):
        raise ValueError("y, X_endog, Z_instruments and X_exog must share the same number of rows")
    q, m = En.shape[1], Z.shape[1]
    if m < q:
        raise ValueError(f"under-identified: {m} excluded instruments < {q} endogenous regressors")
    ones = np.ones((n, 1)) if add_intercept else np.empty((n, 0))
    base = np.hstack([ones, Ex])
    full = np.hstack([base, Z])
    if n <= full.shape[1]:
        raise ValueError("too few observations for first stage")
    if np.linalg.matrix_rank(full) < full.shape[1]:
        raise ValueError("first-stage design is rank deficient")
    fs = []
    hats = []
    for j in range(q):
        bf, fit_f, res_f, dof_f = _ols_core(full, En[:, j])
        hats.append(fit_f)
        rss_f = float(res_f @ res_f)
        if base.shape[1] > 0:
            _, _, res_r, _ = _ols_core(base, En[:, j])
        else:
            res_r = En[:, j]
        rss_r = float(res_r @ res_r)
        fs.append(((rss_r - rss_f) / m) / (rss_f / dof_f) if rss_f > 0 else float("inf"))
    Xhat = np.column_stack(hats)
    W_hat = np.hstack([base, Xhat])
    W_act = np.hstack([base, En])
    if np.linalg.matrix_rank(W_hat) < W_hat.shape[1]:
        raise ValueError("second-stage design is rank deficient")
    beta, *_ = np.linalg.lstsq(W_hat, yv, rcond=None)
    e = yv - W_act @ beta  # structural residuals use ACTUAL endogenous regressors
    k = W_hat.shape[1]
    sigma2 = float(e @ e) / (n - k)
    cov = sigma2 * np.linalg.inv(W_hat.T @ W_hat)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    names = (["intercept"] if add_intercept else []) + [f"exog{i}" for i in range(Ex.shape[1])] + [f"endog{i}" for i in range(q)]
    return TwoSLSResult(beta, tuple(names), se, t, _p_normal(t), tuple(fs), any(f < 10.0 for f in fs),
                        sigma2, n, q, m, e)


@dataclass
class DiDResult:
    did_estimate: float
    mean_treated_pre: float
    mean_treated_post: float
    mean_control_pre: float
    mean_control_post: float
    std_error: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    parallel_trends_slope: float | None = None
    parallel_trends_p_value: float | None = None
    parallel_trends_holds: bool | None = None


def estimate_did(
    y: Any, treated: Any, post: Any, *, pre_period_y: Any = None, pre_period_treated: Any = None,
    pre_period_time: Any = None,
) -> DiDResult:
    yv = np.asarray(y, dtype=float).ravel()
    tr = np.asarray(treated, dtype=float).ravel()
    po = np.asarray(post, dtype=float).ravel()
    if not (len(yv) == len(tr) == len(po)):
        raise ValueError("y, treated, post must have equal length")
    if not (set(np.unique(tr)) <= {0.0, 1.0} and set(np.unique(po)) <= {0.0, 1.0}):
        raise ValueError("treated and post must be binary 0/1")
    cells = {}
    for a in (0, 1):
        for b in (0, 1):
            mask = (tr == a) & (po == b)
            if not mask.any():
                raise ValueError("every treated x post cell needs at least one observation")
            cells[(a, b)] = float(yv[mask].mean())
    did = (cells[(1, 1)] - cells[(1, 0)]) - (cells[(0, 1)] - cells[(0, 0)])
    W = np.column_stack([tr, po, tr * po])
    if len(yv) <= 4:  # saturated 2x2: the estimate is exact but there are no residual degrees of freedom
        nan = float("nan")
        out = DiDResult(did, cells[(1, 0)], cells[(1, 1)], cells[(0, 0)], cells[(0, 1)], nan, nan, nan, nan, nan)
    else:
        fit = fit_ols(W, yv, feature_names=["treated", "post", "treated_x_post"])
        se, t = float(fit.std_errors[3]), float(fit.t_stats[3])
        out = DiDResult(did, cells[(1, 0)], cells[(1, 1)], cells[(0, 0)], cells[(0, 1)], se, t,
                        float(fit.p_values[3]), did - 1.959963984540054 * se, did + 1.959963984540054 * se)
    given = [pre_period_y is not None, pre_period_treated is not None, pre_period_time is not None]
    if any(given):
        if not all(given):
            raise ValueError("pre_period_y, pre_period_treated and pre_period_time must be supplied together")
        py = np.asarray(pre_period_y, dtype=float).ravel()
        pt = np.asarray(pre_period_treated, dtype=float).ravel()
        ptime = np.asarray(pre_period_time, dtype=float).ravel()
        if not (len(py) == len(pt) == len(ptime)):
            raise ValueError("pre-period arrays must have equal length")
        pf = fit_ols(np.column_stack([pt, ptime, pt * ptime]), py, feature_names=["treated", "time", "treated_x_time"])
        out.parallel_trends_slope = float(pf.coefficients[3])
        out.parallel_trends_p_value = float(pf.p_values[3])
        out.parallel_trends_holds = bool(pf.p_values[3] >= 0.05)
    return out


# =========================================================================== #
# Game theory & market design                                                  #
# =========================================================================== #
@dataclass(frozen=True)
class CournotResult:
    quantities: tuple[float, ...]
    total_output: float
    market_price: float
    profits: tuple[float, ...]
    consumer_surplus: float
    hhi: float
    lerner_indices: tuple[float | None, ...]
    active_firms: tuple[int, ...]


def solve_cournot_oligopoly(demand_intercept: float, demand_slope: float, marginal_costs: Sequence[float]) -> CournotResult:
    a, b = _pos("demand_intercept", demand_intercept), _pos("demand_slope", demand_slope)
    costs = [_require_finite("marginal_cost", c) for c in marginal_costs]
    if not costs:
        raise ValueError("marginal_costs must be non-empty")
    if min(costs) < 0:
        raise ValueError("marginal costs must be >= 0")
    active = list(range(len(costs)))
    while True:  # prune firms whose unconstrained Nash quantity is non-positive
        n = len(active)
        sc = sum(costs[i] for i in active)
        q = {i: (a - (n + 1) * costs[i] + sc) / ((n + 1) * b) for i in active}
        neg = [i for i in active if q[i] <= 0]
        if not neg:
            break
        active.remove(max(neg, key=lambda i: costs[i]))  # drop the highest-cost offender first
        if not active:
            raise ValueError("no firm can profitably produce")
    qs = [q.get(i, 0.0) for i in range(len(costs))]
    Q = sum(qs)
    P = a - b * Q
    profits = tuple((P - costs[i]) * qs[i] for i in range(len(costs)))
    return CournotResult(
        quantities=tuple(qs), total_output=Q, market_price=P, profits=profits,
        consumer_surplus=0.5 * b * Q * Q,
        hhi=sum((x / Q) ** 2 for x in qs) * 10_000.0 if Q > 0 else 0.0,
        lerner_indices=tuple(((P - c) / P) if P > 0 and qs[i] > 0 else None for i, c in enumerate(costs)),
        active_firms=tuple(active),
    )


@dataclass(frozen=True)
class StackelbergResult:
    leader_quantity: float
    follower_quantity: float
    market_price: float
    leader_profit: float
    follower_profit: float
    cournot_leader_profit: float
    cournot_follower_profit: float
    leader_profit_advantage_over_cournot: float
    regime: str  # "interior" | "deterrence"


def solve_stackelberg_duopoly(demand_intercept: float, demand_slope: float, leader_mc: float, follower_mc: float) -> StackelbergResult:
    a, b = _pos("demand_intercept", demand_intercept), _pos("demand_slope", demand_slope)
    cl, cf = _require_finite("leader_mc", leader_mc), _require_finite("follower_mc", follower_mc)
    if min(cl, cf) < 0:
        raise ValueError("marginal costs must be >= 0")
    if cl >= a:
        raise ValueError("leader cost >= demand intercept: leader cannot profitably produce")

    def follower(ql: float) -> float:
        return max(0.0, (a - cf - b * ql) / (2.0 * b))

    def profit_l(ql: float) -> float:
        return (a - b * (ql + follower(ql)) - cl) * ql

    q_int = (a + cf - 2.0 * cl) / (2.0 * b)  # interior optimum when follower active
    q_det = (a - cf) / b  # smallest leader output driving follower to zero
    q_mon = (a - cl) / (2.0 * b)
    candidates = [q for q in (q_int, q_det, q_mon) if q > 0]
    ql = max(candidates, key=profit_l)
    qf = follower(ql)
    P = a - b * (ql + qf)
    regime = "interior" if qf > 0 else "deterrence"
    cn = solve_cournot_oligopoly(a, b, [cl, cf])
    pl, pf = (P - cl) * ql, (P - cf) * qf
    return StackelbergResult(ql, qf, P, pl, pf, cn.profits[0], cn.profits[1], pl - cn.profits[0], regime)


@dataclass(frozen=True)
class VickreyResult:
    winner: str | None
    winning_bid: float
    price_paid: float
    winner_surplus: float
    surpluses: dict[str, float]
    payments: dict[str, float]
    truthful_is_weakly_dominant: bool
    dsic_violations: tuple[tuple[str, float, float, float], ...]  # (bidder, deviation_bid, truthful_u, deviation_u)
    deviations_checked: int


def _second_price(bids: Mapping[str, float]) -> tuple[str | None, float]:
    if not bids:
        return None, 0.0
    order = sorted(bids, key=lambda k: (-bids[k], k))  # ties: lowest bidder id wins
    return order[0], (bids[order[1]] if len(order) > 1 else 0.0)


def verify_vickrey_auction(
    valuations: Mapping[str, float], bids: Mapping[str, float] | None = None,
    *, deviation_factors: Sequence[float] = (0.25, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0),
) -> VickreyResult:
    if not valuations:
        raise ValueError("valuations must be non-empty")
    vals = {k: _require_finite(f"valuation[{k}]", v) for k, v in valuations.items()}
    if min(vals.values()) < 0:
        raise ValueError("valuations must be >= 0")
    actual = dict(vals) if bids is None else {k: _require_finite(f"bid[{k}]", v) for k, v in bids.items()}
    if set(actual) != set(vals):
        raise ValueError("bids must cover exactly the bidders in valuations")
    if min(actual.values()) < 0:
        raise ValueError("bids must be >= 0")

    def utility(bidder: str, bid_profile: Mapping[str, float]) -> float:
        w, pay = _second_price(bid_profile)
        return vals[bidder] - pay if w == bidder else 0.0

    winner, price = _second_price(actual)
    payments = {k: (price if k == winner else 0.0) for k in vals}
    surpluses = {k: (vals[k] - price if k == winner else 0.0) for k in vals}
    violations = []
    checked = 0
    for i, v in vals.items():
        others = {k: b for k, b in actual.items() if k != i}
        u_truth = utility(i, {**others, i: v})
        devs = {v * f for f in deviation_factors} | {0.0, v + 1.0}
        for dbid in sorted(devs):
            checked += 1
            u_dev = utility(i, {**others, i: dbid})
            if u_dev > u_truth + 1e-12:
                violations.append((i, dbid, u_truth, u_dev))
    return VickreyResult(winner, actual[winner] if winner else 0.0, price, surpluses.get(winner, 0.0) if winner else 0.0,
                         surpluses, payments, not violations, tuple(violations), checked)


# =========================================================================== #
# Manifest, horizontal export, Econ-Comp-10                                    #
# =========================================================================== #
def build_economics_manifest(storage_root: str = DEFAULT_STORAGE_ROOT, *, created_at_et: str | None = None) -> Any:
    return _assemble_manifest(
        ontology={
            "concepts": ["market", "agent", "firm", "auction", "policy_rule", "panel", "incentive", "equilibrium"],
            "relations": ["responds_to", "clears", "distorts", "bids_in", "instruments", "treats"],
            "entities": ["market", "agent", "firm", "auction", "policy_rule", "panel"],
            "subdomains": ["microeconomics", "macroeconomics", "econometrics", "game_theory"],
            "identities": ["surplus_conservation", "tax_incidence_elasticity_ratio", "golden_rule"],
        },
        shared_capabilities=["numeric_validation", "deterministic_digest", "et_timestamps"],
        specialist_capabilities=[
            "solve_linear_market_equilibrium", "solve_ces_equilibrium", "solve_solow_swan", "solve_is_lm",
            "compute_taylor_rule", "fit_ols", "fit_2sls", "estimate_did", "solve_cournot_oligopoly",
            "solve_stackelberg_duopoly", "verify_vickrey_auction",
        ],
        data_sources=[{"name": "caller_supplied_arrays", "kind": "in_memory", "network": False}],
        math_engines=["closed_form_equilibria", "numpy_lstsq", "bracketed_bisection", "simpson_quadrature"],
        simulators=["cournot_active_set", "vickrey_deviation_sweep"],
        verification_gates=["Econ-Comp-10", "surplus_identity", "2sls_structural_residuals", "weak_instrument_f_lt_10"],
        benchmarks=[BENCHMARK_NAME],
        portability={"python": ">=3.10", "dependencies": ["stdlib", "numpy"], "network": False},
        contribution_policy={"requires_tests": True, "requires_verification_gate": True, "secrets_in_artifacts": False},
        storage_root=storage_root,
        created_at_et=created_at_et,
    )


def export_horizontal_capabilities(*, published_at_et: str | None = None) -> list[Any]:
    return _assemble_assets(
        [
            {"name": "linear_market_tax_incidence", "kind": "math_solver", "entrypoint": "solve_linear_market_equilibrium",
             "description": "Linear supply/demand equilibrium, tax incidence and exact Harberger DWL.", "tags": ["micro"]},
            {"name": "solow_swan_golden_rule", "kind": "math_solver", "entrypoint": "solve_solow_swan",
             "description": "Solow-Swan steady state and golden-rule efficiency check.", "tags": ["macro"]},
            {"name": "two_stage_least_squares", "kind": "statistical_estimator", "entrypoint": "fit_2sls",
             "description": "2SLS with correct structural residuals and weak-instrument F warning.", "tags": ["econometrics", "causal"]},
            {"name": "difference_in_differences", "kind": "statistical_estimator", "entrypoint": "estimate_did",
             "description": "DiD with parallel-trends pre-period check.", "tags": ["econometrics", "causal"]},
            {"name": "cournot_stackelberg", "kind": "math_solver", "entrypoint": "solve_cournot_oligopoly",
             "description": "N-firm Cournot with active-set pruning and Stackelberg comparison.", "tags": ["game_theory"]},
            {"name": "vickrey_dsic_verifier", "kind": "formal_verifier", "entrypoint": "verify_vickrey_auction",
             "description": "Second-price auction with unilateral-deviation DSIC check.", "tags": ["mechanism_design"]},
        ],
        published_at_et,
    )


def run_econ_comp_10() -> CompReport:
    def c1():
        r = solve_linear_market_equilibrium(LinearMarket(100, 2, 10, 1))
        return _close(r.price, 30.0) and _close(r.quantity, 40.0) and _close(r.consumer_surplus, 400.0), {"p": r.price}

    def c2():
        r = solve_linear_market_equilibrium(LinearMarket(100, 2, 10, 1), per_unit_tax=6.0)
        return (_close(r.buyer_share, 1 / 3) and _close(r.deadweight_loss, 0.5 * 6 * (40 - r.quantity_after_tax))
                and r.surplus_identity_residual < 1e-9), {"dwl": r.deadweight_loss}

    def c3():
        r = solve_ces_equilibrium(100.0, 1.0, 1.0, 1.0, per_unit_tax=2.0)
        return r.residual < 1e-9 and _close(r.price, 10.0) and r.buyer_share + r.seller_share > 0.999999, {"pb": r.buyer_price}

    def c4():
        r = solve_solow_swan(0.3, 0.01, 0.02, 0.05, 0.3)
        return _close(r.s_gold, 0.3) and not r.dynamically_inefficient and r.c_gold >= r.c_star - 1e-12, {"k": r.k_star}

    def c5():
        r = solve_is_lm(200, 0.75, 300, 25, 400, 400, 1000, 0.5, 50)
        is_lhs = (1 - 0.75) * r.y_star + 25 * r.r_star
        lm_lhs = 0.5 * r.y_star - 50 * r.r_star
        return _close(is_lhs, 200 - 300 + 300 + 400) and _close(lm_lhs, 1000), {"y": r.y_star}

    def c6():
        r = compute_taylor_rule(2.0, 3.0, 2.0, -1.0)
        return _close(r.nominal_rate, 2 + 3 + 0.5 * 1 - 0.5), {"i": r.nominal_rate}

    def c7():
        rng = np.random.default_rng(7)
        x = rng.normal(size=400)
        y = 2.0 + 3.0 * x + rng.normal(scale=0.1, size=400)
        r = fit_ols(x, y)
        return abs(r.coefficients[1] - 3.0) < 0.05 and r.r_squared > 0.99, {"b": float(r.coefficients[1])}

    def c8():
        rng = np.random.default_rng(11)
        n = 4000
        z, u = rng.normal(size=n), rng.normal(size=n)
        x = z + u + 0.2 * rng.normal(size=n)
        y = 1.0 + 2.0 * x + 3.0 * u
        iv, ols = fit_2sls(y, x, z), fit_ols(x, y)
        return abs(iv.coefficients[-1] - 2.0) < 0.2 and ols.coefficients[1] - 2.0 > 0.5, {"iv": float(iv.coefficients[-1])}

    def c9():
        r = solve_cournot_oligopoly(100, 1, [10, 10])
        s = solve_stackelberg_duopoly(100, 1, 10, 10)
        return (_close(r.total_output, 60.0) and s.leader_profit_advantage_over_cournot > 0
                and _close(s.leader_quantity, 45.0)), {"q": r.total_output}

    def c10():
        r = verify_vickrey_auction({"a": 10.0, "b": 7.0, "c": 3.0})
        return r.winner == "a" and _close(r.price_paid, 7.0) and r.truthful_is_weakly_dominant, {"price": r.price_paid}

    cases = [
        _run_case("E01", "Linear equilibrium", c1), _run_case("E02", "Tax incidence + DWL", c2),
        _run_case("E03", "CES with tax", c3), _run_case("E04", "Solow golden rule", c4),
        _run_case("E05", "IS-LM", c5), _run_case("E06", "Taylor rule", c6), _run_case("E07", "OLS recovery", c7),
        _run_case("E08", "2SLS vs OLS bias", c8), _run_case("E09", "Cournot/Stackelberg", c9),
        _run_case("E10", "Vickrey DSIC", c10),
    ]
    return CompReport(**_summarize("Econ-Comp-10", cases))
