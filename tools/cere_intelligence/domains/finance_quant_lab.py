"""Finance quant lab: exact option pricing / Greeks, CRR trees, implied vol, risk, rigor gate.

Research and simulation only.  Pure Python ``math`` + NumPy; no scipy, no network,
no live execution.  Timestamps are US Eastern Time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

import numpy as np

from .domain_sdk import (
    DomainManifest,
    DomainPermissions,
    EnvironmentBoundaryError,
    et_now_iso,
)

# --------------------------------------------------------------------------- manifest
FINANCE_QUANT_MANIFEST: DomainManifest = DomainManifest(
    domain_id="finance.options_quant",
    parent="finance",
    version="1.0.0",
    ontology={
        "concepts": ["option", "underlying", "greek", "implied_volatility", "portfolio", "stress_scenario"],
        "relations": ["prices", "hedges", "stresses", "parity_with"],
    },
    shared_capabilities=["numerical_verification", "evidence_tracking"],
    specialist_capabilities=[
        "black_scholes_greeks",
        "crr_binomial_pricing",
        "implied_volatility_solver",
        "portfolio_stress_testing",
        "risk_metrics",
        "anti_illusion_strategy_validation",
    ],
    data_sources=[{"name": "synthetic_deterministic_inputs", "kind": "synthetic", "network": False}],
    math_engines=["black_scholes_merton_closed_form", "crr_binomial_tree", "newton_bisection_iv_solver"],
    simulators=["deterministic_stress_grid", "walk_forward_backtest_validator"],
    verification_gates=[
        "put_call_parity",
        "finite_difference_greeks",
        "no_arbitrage_bounds",
        "anti_illusion_rigor_gate",
        "finance_quant_12_suite",
    ],
    permissions=DomainPermissions(live_execution=False),
    benchmarks=["Finance-Quant-12"],
).validate()


class ArbitrageBoundError(ValueError):
    """A price / implied-volatility request violates no-arbitrage bounds (fail-closed)."""


# --------------------------------------------------------------------------- math helpers
_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def _check_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _check_option_type(option_type: str) -> str:
    if not isinstance(option_type, str) or option_type.lower() not in {"call", "put"}:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    return option_type.lower()


def _validate_market(spot: float, strike: float, rate: float, time_years: float, vol: float, div_yield: float) -> tuple[float, ...]:
    s = _check_finite("spot", spot)
    k = _check_finite("strike", strike)
    r = _check_finite("rate", rate)
    t = _check_finite("time_years", time_years)
    v = _check_finite("vol", vol)
    q = _check_finite("div_yield", div_yield)
    if s <= 0.0:
        raise ValueError("spot must be > 0")
    if k <= 0.0:
        raise ValueError("strike must be > 0")
    if t < 0.0:
        raise ValueError("time_years must be >= 0")
    if v < 0.0:
        raise ValueError("vol must be >= 0")
    return s, k, r, t, v, q


# --------------------------------------------------------------------------- Black-Scholes-Merton
@dataclass(frozen=True)
class BlackScholesResult:
    price: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    d1: float
    d2: float
    option_type: str
    spot: float
    strike: float
    rate: float
    time_years: float
    vol: float
    div_yield: float


def black_scholes_price_and_greeks(
    spot: float,
    strike: float,
    rate: float,
    time_years: float,
    vol: float,
    option_type: str,
    div_yield: float = 0.0,
) -> BlackScholesResult:
    """Black-Scholes-Merton price and analytical Greeks (theta is dV/dt, annualised)."""
    kind = _check_option_type(option_type)
    s, k, r, t, v, q = _validate_market(spot, strike, rate, time_years, vol, div_yield)
    is_call = kind == "call"
    fwd_s = s * math.exp(-q * t)
    disc_k = k * math.exp(-r * t)

    def build(price: float, delta: float, gamma: float, theta: float, vega: float, rho: float, d1: float, d2: float) -> BlackScholesResult:
        return BlackScholesResult(price, delta, gamma, theta, vega, rho, d1, d2, kind, s, k, r, t, v, q)

    if t == 0.0:
        # Expiry: intrinsic value, step-function delta, no time value sensitivities.
        intrinsic = max(s - k, 0.0) if is_call else max(k - s, 0.0)
        if is_call:
            delta = 1.0 if s > k else (0.5 if s == k else 0.0)
        else:
            delta = -1.0 if s < k else (-0.5 if s == k else 0.0)
        d = math.inf if s > k else (-math.inf if s < k else 0.0)
        return build(intrinsic, delta, 0.0, 0.0, 0.0, 0.0, d, d)

    if v == 0.0:
        # Deterministic forward: value is the discounted intrinsic of the forward.
        itm = fwd_s > disc_k if is_call else fwd_s < disc_k
        atm = fwd_s == disc_k
        if is_call:
            price = max(fwd_s - disc_k, 0.0)
            delta = math.exp(-q * t) if itm else (0.5 * math.exp(-q * t) if atm else 0.0)
            theta = (q * fwd_s - r * disc_k) if itm else 0.0
            rho = k * t * math.exp(-r * t) if itm else 0.0
        else:
            price = max(disc_k - fwd_s, 0.0)
            delta = -math.exp(-q * t) if itm else (-0.5 * math.exp(-q * t) if atm else 0.0)
            theta = (r * disc_k - q * fwd_s) if itm else 0.0
            rho = -k * t * math.exp(-r * t) if itm else 0.0
        d = math.inf if fwd_s > disc_k else (-math.inf if fwd_s < disc_k else 0.0)
        return build(price, delta, 0.0, theta, 0.0, rho, d, d)

    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * v * v) * t) / (v * sqrt_t)
    d2 = d1 - v * sqrt_t
    pdf1 = _norm_pdf(d1)
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    gamma = disc_q * pdf1 / (s * v * sqrt_t)
    vega = s * disc_q * pdf1 * sqrt_t
    decay = -s * disc_q * pdf1 * v / (2.0 * sqrt_t)
    if is_call:
        price = s * disc_q * _norm_cdf(d1) - k * disc_r * _norm_cdf(d2)
        delta = disc_q * _norm_cdf(d1)
        theta = decay - r * k * disc_r * _norm_cdf(d2) + q * s * disc_q * _norm_cdf(d1)
        rho = k * t * disc_r * _norm_cdf(d2)
    else:
        price = k * disc_r * _norm_cdf(-d2) - s * disc_q * _norm_cdf(-d1)
        delta = disc_q * (_norm_cdf(d1) - 1.0)
        theta = decay + r * k * disc_r * _norm_cdf(-d2) - q * s * disc_q * _norm_cdf(-d1)
        rho = -k * t * disc_r * _norm_cdf(-d2)
    return build(price, delta, gamma, theta, vega, rho, d1, d2)


@dataclass(frozen=True)
class PutCallParityResult:
    holds: bool
    lhs: float
    rhs: float
    abs_error: float
    tol: float


def verify_put_call_parity(
    call_price: float,
    put_price: float,
    spot: float,
    strike: float,
    rate: float,
    time_years: float,
    div_yield: float = 0.0,
    tol: float = 1e-10,
) -> PutCallParityResult:
    """Check ``C - P == S e^{-qT} - K e^{-rT}`` within ``tol``.

    Raises ``ValueError`` if ``tol`` is negative or non-finite.
    """
    c = _check_finite("call_price", call_price)
    p = _check_finite("put_price", put_price)
    s, k, r, t, _v, q = _validate_market(spot, strike, rate, time_years, 0.0, div_yield)
    tol_f = _check_finite("tol", tol)
    if tol_f < 0.0:
        raise ValueError(f"tol must be >= 0.0, got {tol!r}")
    lhs = c - p
    rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
    err = abs(lhs - rhs)
    return PutCallParityResult(holds=err <= tol_f, lhs=lhs, rhs=rhs, abs_error=err, tol=tol_f)


# --------------------------------------------------------------------------- CRR binomial
def crr_binomial_price(
    spot: float,
    strike: float,
    rate: float,
    time_years: float,
    vol: float,
    steps: int,
    option_type: str,
    american: bool = False,
    div_yield: float = 0.0,
) -> float:
    """Cox-Ross-Rubinstein binomial price (vectorised backward induction)."""
    kind = _check_option_type(option_type)
    s, k, r, t, v, q = _validate_market(spot, strike, rate, time_years, vol, div_yield)
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be an integer >= 1")
    n = int(steps)
    sign = 1.0 if kind == "call" else -1.0

    def intrinsic(prices: np.ndarray) -> np.ndarray:
        return np.maximum(sign * (prices - k), 0.0)

    if t == 0.0:
        return float(intrinsic(np.array([s]))[0])

    if v == 0.0:
        if not american:
            fwd = s * math.exp(-q * t)
            return max(sign * (fwd - k * math.exp(-r * t)), 0.0)
        times = np.linspace(0.0, t, n + 1)
        path = s * np.exp((r - q) * times)
        return float(np.max(np.exp(-r * times) * intrinsic(path)))

    dt = t / n
    u = math.exp(v * math.sqrt(dt))
    d = 1.0 / u
    if not u > d:
        raise ValueError("degenerate tree: up and down factors coincide; increase vol or time step")
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"risk-neutral probability {p!r} outside (0, 1): arbitrage condition violated; increase steps")
    disc = math.exp(-r * dt)
    log_step = v * math.sqrt(dt)
    js = np.arange(n + 1, dtype=float)
    values = intrinsic(s * np.exp(log_step * (2.0 * js - n)))
    for i in range(n - 1, -1, -1):
        values = disc * (p * values[1 : i + 2] + (1.0 - p) * values[: i + 1])
        if american:
            node_prices = s * np.exp(log_step * (2.0 * js[: i + 1] - i))
            values = np.maximum(values, intrinsic(node_prices))
    return float(values[0])


# --------------------------------------------------------------------------- implied volatility
def solve_implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    rate: float,
    time_years: float,
    option_type: str,
    div_yield: float = 0.0,
    tol: float = 1e-9,
    max_iter: int = 100,
    vol_low: float = 1e-6,
    vol_high: float = 5.0,
) -> float:
    """Implied volatility via safeguarded Newton-Raphson + bisection; fail-closed on arbitrage."""
    kind = _check_option_type(option_type)
    mp = _check_finite("market_price", market_price)
    s, k, r, t, _v, q = _validate_market(spot, strike, rate, time_years, 0.0, div_yield)
    if t <= 0.0:
        raise ValueError("time_years must be > 0 for implied volatility")
    tol_f = _check_finite("tol", tol)
    if tol_f <= 0.0:
        raise ValueError("tol must be > 0")
    lo = _check_finite("vol_low", vol_low)
    hi = _check_finite("vol_high", vol_high)
    if not 0.0 < lo < hi:
        raise ValueError("require 0 < vol_low < vol_high")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be an integer >= 1")

    fwd_s = s * math.exp(-q * t)
    disc_k = k * math.exp(-r * t)
    if kind == "call":
        lower, upper = max(0.0, fwd_s - disc_k), fwd_s
    else:
        lower, upper = max(0.0, disc_k - fwd_s), disc_k
    if mp <= lower + 1e-12:
        raise ArbitrageBoundError(f"market price {mp} is at or below the no-arbitrage lower bound {lower}")
    if mp >= upper - 1e-12:
        raise ArbitrageBoundError(f"market price {mp} is at or above the no-arbitrage upper bound {upper}")

    def price(vol: float) -> float:
        return black_scholes_price_and_greeks(s, k, r, t, vol, kind, q).price

    while price(hi) < mp and hi < 20.0:
        hi = min(hi * 2.0, 20.0)
    if price(hi) < mp:
        raise ArbitrageBoundError("market price cannot be bracketed by any volatility up to 20.0")
    if price(lo) > mp:
        raise ArbitrageBoundError(f"market price {mp} is below the model price at vol_low={lo}")

    sigma = min(max(0.2, lo), hi)
    for _ in range(max_iter):
        res = black_scholes_price_and_greeks(s, k, r, t, sigma, kind, q)
        diff = res.price - mp
        if abs(diff) < tol_f:
            return sigma
        if diff > 0.0:
            hi = sigma
        else:
            lo = sigma
        if abs(hi - lo) < tol_f:
            return 0.5 * (lo + hi)
        nxt = sigma - diff / res.vega if res.vega > 1e-14 else math.nan
        sigma = nxt if (math.isfinite(nxt) and lo < nxt < hi) else 0.5 * (lo + hi)
    raise ValueError("implied volatility solver did not converge")


# --------------------------------------------------------------------------- portfolio Greeks & stress
@dataclass(frozen=True)
class OptionLeg:
    quantity: float
    spot: float
    strike: float
    rate: float
    time_years: float
    vol: float
    option_type: str  # "call" | "put" | "underlying"
    div_yield: float = 0.0
    contract_multiplier: float = 1.0
    label: str = ""


@dataclass(frozen=True)
class LegResult:
    label: str
    option_type: str
    quantity: float
    value: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


@dataclass(frozen=True)
class PortfolioGreeksResult:
    market_value: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    leg_results: tuple[LegResult, ...] = field(default_factory=tuple)


def _evaluate_leg(leg: OptionLeg) -> LegResult:
    qty = _check_finite("quantity", leg.quantity)
    mult = _check_finite("contract_multiplier", leg.contract_multiplier)
    kind = leg.option_type.lower() if isinstance(leg.option_type, str) else ""
    scale = qty * mult
    if kind == "underlying":
        s = _check_finite("spot", leg.spot)
        if s <= 0.0:
            raise ValueError("spot must be > 0")
        return LegResult(leg.label, kind, qty, scale * s, scale, 0.0, 0.0, 0.0, 0.0)
    if kind not in {"call", "put"}:
        raise ValueError(f"option_type must be 'call', 'put' or 'underlying', got {leg.option_type!r}")
    bs = black_scholes_price_and_greeks(leg.spot, leg.strike, leg.rate, leg.time_years, leg.vol, kind, leg.div_yield)
    return LegResult(
        leg.label, kind, qty, scale * bs.price, scale * bs.delta, scale * bs.gamma,
        scale * bs.theta, scale * bs.vega, scale * bs.rho,
    )


def aggregate_portfolio_greeks(legs: Sequence[OptionLeg]) -> PortfolioGreeksResult:
    """Sum value and Greeks over legs (underlying legs contribute value and delta only)."""
    if len(legs) == 0:
        raise ValueError("legs must be non-empty")
    results = tuple(_evaluate_leg(leg) for leg in legs)
    return PortfolioGreeksResult(
        market_value=math.fsum(r.value for r in results),
        delta=math.fsum(r.delta for r in results),
        gamma=math.fsum(r.gamma for r in results),
        theta=math.fsum(r.theta for r in results),
        vega=math.fsum(r.vega for r in results),
        rho=math.fsum(r.rho for r in results),
        leg_results=results,
    )


@dataclass(frozen=True)
class StressScenarioPoint:
    spot_shock: float
    vol_shock: float
    shocked_value: float
    pnl: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


@dataclass(frozen=True)
class StressTestReport:
    base_value: float
    base_greeks: PortfolioGreeksResult
    points: tuple[StressScenarioPoint, ...]
    worst_case_pnl: float
    best_case_pnl: float
    worst_case_point: StressScenarioPoint
    best_case_point: StressScenarioPoint
    generated_at_et: str


def stress_test_scenarios(legs: Sequence[OptionLeg], spot_shocks: Sequence[float], vol_shocks: Sequence[float]) -> StressTestReport:
    """Evaluate every (spot_shock, vol_shock) pair: spot*(1+shock), vol=max(1e-6, vol+shock)."""
    if len(spot_shocks) == 0 or len(vol_shocks) == 0:
        raise ValueError("spot_shocks and vol_shocks must be non-empty")
    base = aggregate_portfolio_greeks(legs)
    points: list[StressScenarioPoint] = []
    for ss in spot_shocks:
        ss_f = _check_finite("spot_shock", ss)
        for vs in vol_shocks:
            vs_f = _check_finite("vol_shock", vs)
            shocked: list[OptionLeg] = []
            for leg in legs:
                new_spot = leg.spot * (1.0 + ss_f)
                if not new_spot > 0.0:
                    raise ValueError(f"spot shock {ss_f} yields non-positive spot for leg {leg.label!r}")
                shocked.append(replace(leg, spot=new_spot, vol=max(1e-6, leg.vol + vs_f)))
            agg = aggregate_portfolio_greeks(shocked)
            points.append(
                StressScenarioPoint(
                    ss_f, vs_f, agg.market_value, agg.market_value - base.market_value,
                    agg.delta, agg.gamma, agg.theta, agg.vega, agg.rho,
                )
            )
    worst = min(points, key=lambda p: p.pnl)
    best = max(points, key=lambda p: p.pnl)
    return StressTestReport(
        base_value=base.market_value,
        base_greeks=base,
        points=tuple(points),
        worst_case_pnl=worst.pnl,
        best_case_pnl=best.pnl,
        worst_case_point=worst,
        best_case_point=best,
        generated_at_et=et_now_iso(),
    )


# --------------------------------------------------------------------------- risk metrics
@dataclass(frozen=True)
class RiskMetricsResult:
    observations: int
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    historical_var: float
    historical_cvar: float
    var_confidence: float
    periods_per_year: int


def compute_risk_metrics(
    returns: Sequence[float],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    var_confidence: float = 0.95,
) -> RiskMetricsResult:
    """Risk / return statistics for a periodic simple-return series.

    Sharpe and Sortino use per-period excess returns over ``risk_free_rate / periods_per_year``.
    Undefined ratios (zero volatility / zero downside deviation) are ``nan``.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("returns must be a 1-D sequence with at least 2 observations")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns must be finite")
    if np.any(arr <= -1.0):
        raise ValueError("returns must all be > -1.0")
    rf = _check_finite("risk_free_rate", risk_free_rate)
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, (int, np.integer)) or periods_per_year < 1:
        raise ValueError("periods_per_year must be an integer >= 1")
    ppy = int(periods_per_year)
    conf = _check_finite("var_confidence", var_confidence)
    if not 0.0 < conf < 1.0:
        raise ValueError("var_confidence must be in (0, 1)")

    n = int(arr.size)
    growth = np.cumprod(1.0 + arr)
    total = float(growth[-1] - 1.0)
    ann_ret = float(growth[-1] ** (ppy / n) - 1.0)
    std = float(np.std(arr, ddof=1))
    ann_vol = std * math.sqrt(ppy)
    excess = arr - rf / ppy
    mean_excess = float(np.mean(excess))
    sharpe = mean_excess / std * math.sqrt(ppy) if std > 0.0 else math.nan
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    sortino = mean_excess / downside * math.sqrt(ppy) if downside > 0.0 else math.nan
    wealth = np.concatenate(([1.0], growth))
    peaks = np.maximum.accumulate(wealth)
    max_dd = float(np.max(1.0 - wealth / peaks))
    q = float(np.quantile(arr, 1.0 - conf))
    var = max(0.0, -q)
    tail = arr[arr <= q]
    cvar = max(0.0, -float(np.mean(tail)))
    cvar = max(cvar, var)
    return RiskMetricsResult(
        observations=n,
        total_return=total,
        annualized_return=ann_ret,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        historical_var=var,
        historical_cvar=cvar,
        var_confidence=conf,
        periods_per_year=ppy,
    )


# --------------------------------------------------------------------------- anti-illusion gate
@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: str
    train_start: float
    train_end: float
    test_start: float
    test_end: float
    oos_return: float


@dataclass(frozen=True)
class StrategyValidationSpec:
    strategy_id: str
    in_sample_returns: Sequence[float]
    out_of_sample_returns: Sequence[float]
    walk_forward_folds: Sequence[WalkForwardFold]
    signal_timestamps: Sequence[float]
    execution_timestamps: Sequence[float]
    transaction_cost_bps: float
    slippage_bps: float
    market_impact_bps: float
    turnover_per_period: float = 1.0
    survivorship_bias_audited: bool = False
    includes_delisted_assets: bool = False
    live_execution: bool = False
    min_oos_samples: int = 20
    min_oos_fraction: float = 0.20


@dataclass(frozen=True)
class StrategyRigorReport:
    strategy_id: str
    passed: bool
    checks: dict[str, bool]
    failures: list[str]
    total_friction_bps_per_period: float
    gross_oos_mean_return: float
    net_oos_mean_return: float
    net_oos_metrics: RiskMetricsResult | None
    live_execution_blocked: bool
    evaluated_at_et: str


def _finite_seq(values: Sequence[float]) -> np.ndarray | None:
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        return None
    return arr


def _positive(value: float) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0.0


def validate_strategy_rigor(spec: StrategyValidationSpec, *, raise_on_live_execution: bool = False) -> StrategyRigorReport:
    """Fail-closed anti-illusion gate for research strategies (never permits live execution)."""
    failures: list[str] = []
    checks: dict[str, bool] = {}

    # 1. research boundary
    live_blocked = spec.live_execution is not False
    if live_blocked and raise_on_live_execution:
        raise EnvironmentBoundaryError(f"strategy {spec.strategy_id!r}: live execution is prohibited in the finance quant lab")
    checks["research_boundary"] = not live_blocked
    if live_blocked:
        failures.append("live_execution_prohibited")

    # 2. out-of-sample split
    is_arr = _finite_seq(spec.in_sample_returns)
    oos_arr = _finite_seq(spec.out_of_sample_returns)
    oos_ok = False
    if is_arr is not None and oos_arr is not None:
        n_is, n_oos = len(is_arr), len(oos_arr)
        frac = n_oos / (n_is + n_oos) if (n_is + n_oos) else 0.0
        oos_ok = n_oos >= spec.min_oos_samples and n_is >= 1 and frac >= spec.min_oos_fraction
    checks["oos_split"] = oos_ok
    if not oos_ok:
        failures.append("insufficient_out_of_sample_split")

    # 3. walk-forward
    folds = list(spec.walk_forward_folds)
    wf_ok = len(folds) >= 2
    for i, f in enumerate(folds):
        try:
            ordered = f.train_start < f.train_end < f.test_start < f.test_end and math.isfinite(f.oos_return)
        except TypeError:
            ordered = False
        if not ordered:
            wf_ok = False
            break
        if i > 0:
            prev = folds[i - 1]
            if not (f.train_end > prev.train_end and f.test_start >= prev.test_end):
                wf_ok = False
                break
    checks["walk_forward"] = wf_ok
    if not wf_ok:
        failures.append("walk_forward_invalid")

    # 4. cost deduction
    cost_ok = all(
        _positive(x)
        for x in (spec.transaction_cost_bps, spec.slippage_bps, spec.market_impact_bps, spec.turnover_per_period)
    )
    friction_bps = 0.0
    friction = 0.0
    if cost_ok:
        friction_bps = (spec.transaction_cost_bps + spec.slippage_bps + spec.market_impact_bps) * spec.turnover_per_period
        friction = friction_bps * 1e-4
    gross_mean = float(np.mean(oos_arr)) if oos_arr is not None and len(oos_arr) else math.nan
    net_mean = gross_mean - friction if cost_ok else gross_mean
    net_metrics: RiskMetricsResult | None = None
    if cost_ok and oos_arr is not None and len(oos_arr) >= 2:
        try:
            net_metrics = compute_risk_metrics(oos_arr - friction)
        except ValueError:
            cost_ok = False
    checks["cost_deduction"] = cost_ok
    if not cost_ok:
        failures.append("cost_deduction_invalid")

    # 5. look-ahead bias
    sig = _finite_seq(spec.signal_timestamps)
    exe = _finite_seq(spec.execution_timestamps)
    la_ok = False
    if sig is None or exe is None or len(sig) != len(exe) or len(sig) < 1:
        failures.append("signal_execution_timestamps_invalid")
    elif bool(np.all(sig < exe)):
        la_ok = True
    else:
        failures.append("look_ahead_bias_detected")
    checks["no_look_ahead_bias"] = la_ok

    # 6. survivorship bias
    surv_ok = spec.survivorship_bias_audited is True and spec.includes_delisted_assets is True
    checks["survivorship_bias_audit"] = surv_ok
    if not surv_ok:
        failures.append("survivorship_bias_unaudited")

    return StrategyRigorReport(
        strategy_id=spec.strategy_id,
        passed=all(checks.values()),
        checks=checks,
        failures=failures,
        total_friction_bps_per_period=friction_bps,
        gross_oos_mean_return=gross_mean,
        net_oos_mean_return=net_mean,
        net_oos_metrics=net_metrics,
        live_execution_blocked=live_blocked,
        evaluated_at_et=et_now_iso(),
    )


# --------------------------------------------------------------------------- Finance-Quant-12 suite
@dataclass(frozen=True)
class QuantTaskResult:
    task_id: str
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FinanceQuantSuiteReport:
    suite: str
    results: tuple[QuantTaskResult, ...]
    passed_count: int
    total: int
    all_passed: bool
    generated_at_et: str


def _clean_spec() -> StrategyValidationSpec:
    in_sample = [0.0005 + 0.004 * math.sin(0.7 * i) for i in range(80)]
    oos = [0.0020 + 0.004 * math.cos(0.5 * i) for i in range(40)]
    folds = [
        WalkForwardFold("wf1", 0.0, 100.0, 101.0, 150.0, 0.011),
        WalkForwardFold("wf2", 0.0, 150.0, 151.0, 200.0, 0.009),
        WalkForwardFold("wf3", 0.0, 200.0, 201.0, 250.0, 0.012),
    ]
    sig = [float(i) for i in range(40)]
    return StrategyValidationSpec(
        strategy_id="fq12-clean",
        in_sample_returns=in_sample,
        out_of_sample_returns=oos,
        walk_forward_folds=folds,
        signal_timestamps=sig,
        execution_timestamps=[t + 0.5 for t in sig],
        transaction_cost_bps=1.0,
        slippage_bps=1.0,
        market_impact_bps=0.5,
        turnover_per_period=1.0,
        survivorship_bias_audited=True,
        includes_delisted_assets=True,
    )


def _raises(exc: type[BaseException], fn: Callable[[], object]) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _fq01() -> tuple[bool, str]:
    c = black_scholes_price_and_greeks(42, 40, 0.10, 0.5, 0.20, "call")
    p = black_scholes_price_and_greeks(42, 40, 0.10, 0.5, 0.20, "put")
    ok = abs(c.price - 4.7594) < 5e-4 and abs(p.price - 0.8086) < 5e-4
    return ok, f"Hull call={c.price:.6f} put={p.price:.6f}"


def _fq02() -> tuple[bool, str]:
    worst = 0.0
    for q in (0.0, 0.03):
        c = black_scholes_price_and_greeks(100, 95, 0.04, 1.3, 0.27, "call", q).price
        p = black_scholes_price_and_greeks(100, 95, 0.04, 1.3, 0.27, "put", q).price
        res = verify_put_call_parity(c, p, 100, 95, 0.04, 1.3, q)
        worst = max(worst, res.abs_error)
        if not res.holds:
            return False, f"parity violated: {res.abs_error:.3e}"
    return worst < 1e-10, f"max parity error {worst:.3e}"


def _price(kind: str, s: float = 100.0, k: float = 100.0, r: float = 0.05, t: float = 1.0, v: float = 0.2, q: float = 0.02) -> float:
    return black_scholes_price_and_greeks(s, k, r, t, v, kind, q).price


def _fq03() -> tuple[bool, str]:
    h = 1e-3
    worst = 0.0
    for kind in ("call", "put"):
        g = black_scholes_price_and_greeks(100, 105, 0.05, 1.0, 0.2, kind, 0.02)
        up = _price(kind, s=100 + h, k=105)
        dn = _price(kind, s=100 - h, k=105)
        mid = _price(kind, k=105)
        fd_delta = (up - dn) / (2 * h)
        fd_gamma = (up - 2 * mid + dn) / (h * h)
        worst = max(worst, abs(fd_delta - g.delta), abs(fd_gamma - g.gamma) * 1e-2)
    return worst < 1e-6, f"max FD delta/gamma error {worst:.3e}"


def _fq04() -> tuple[bool, str]:
    worst = 0.0
    for kind in ("call", "put"):
        g = black_scholes_price_and_greeks(100, 105, 0.05, 1.0, 0.2, kind, 0.02)
        hv, ht, hr = 1e-5, 1e-5, 1e-6
        fd_vega = (_price(kind, k=105, v=0.2 + hv) - _price(kind, k=105, v=0.2 - hv)) / (2 * hv)
        fd_theta = -(_price(kind, k=105, t=1.0 + ht) - _price(kind, k=105, t=1.0 - ht)) / (2 * ht)
        fd_rho = (_price(kind, k=105, r=0.05 + hr) - _price(kind, k=105, r=0.05 - hr)) / (2 * hr)
        worst = max(worst, abs(fd_vega - g.vega) / 100.0, abs(fd_theta - g.theta) / 10.0, abs(fd_rho - g.rho) / 100.0)
    return worst < 1e-6, f"max FD vega/theta/rho scaled error {worst:.3e}"


def _fq05() -> tuple[bool, str]:
    worst = 0.0
    for kind in ("call", "put"):
        bs = _price(kind, q=0.0)
        tree = crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 2000, kind)
        worst = max(worst, abs(tree - bs))
    return worst < 5e-3, f"max |CRR(2000)-BS| = {worst:.3e}"


def _fq06() -> tuple[bool, str]:
    eu = crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 500, "put")
    am = crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 500, "put", american=True)
    return am - eu > 0.1, f"American put premium {am - eu:.6f}"


def _fq07() -> tuple[bool, str]:
    eu0 = crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 400, "call")
    am0 = crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 400, "call", american=True)
    euq = crr_binomial_price(100, 80, 0.03, 2.0, 0.2, 400, "call", div_yield=0.10)
    amq = crr_binomial_price(100, 80, 0.03, 2.0, 0.2, 400, "call", american=True, div_yield=0.10)
    ok = abs(am0 - eu0) < 1e-9 and amq - euq > 1e-3
    return ok, f"zero-div diff {am0 - eu0:.3e}; dividend premium {amq - euq:.6f}"


def _fq08() -> tuple[bool, str]:
    worst = 0.0
    for kind, strike, q in (("call", 100, 0.0), ("put", 100, 0.02), ("call", 90, 0.01), ("put", 110, 0.0), ("call", 115, 0.03)):
        mp = black_scholes_price_and_greeks(100, strike, 0.03, 0.75, 0.31, kind, q).price
        iv = solve_implied_volatility(mp, 100, strike, 0.03, 0.75, kind, q)
        worst = max(worst, abs(iv - 0.31))
    return worst < 1e-6, f"max IV round-trip error {worst:.3e}"


def _fq09() -> tuple[bool, str]:
    below = _raises(ArbitrageBoundError, lambda: solve_implied_volatility(0.5, 100, 90, 0.05, 1.0, "call"))
    above = _raises(ArbitrageBoundError, lambda: solve_implied_volatility(100.5, 100, 90, 0.05, 1.0, "call"))
    put_below = _raises(ArbitrageBoundError, lambda: solve_implied_volatility(1.0, 100, 120, 0.05, 1.0, "put"))
    return below and above and put_below, f"rejections below={below} above={above} put_below={put_below}"


def _fq10() -> tuple[bool, str]:
    legs = [
        OptionLeg(1, 100, 100, 0.03, 0.5, 0.2, "call", label="long_call"),
        OptionLeg(1, 100, 100, 0.03, 0.5, 0.2, "put", label="long_put"),
        OptionLeg(-0.5, 100, 100, 0.03, 0.5, 0.2, "underlying", label="hedge"),
    ]
    agg = aggregate_portfolio_greeks(legs)
    manual = sum(r.value for r in agg.leg_results)
    report = stress_test_scenarios(legs, (-0.2, -0.1, 0.0, 0.1, 0.2), (-0.05, 0.0, 0.05))
    zero = next(p for p in report.points if p.spot_shock == 0.0 and p.vol_shock == 0.0)
    ok = (
        abs(agg.market_value - manual) < 1e-12
        and len(report.points) == 15
        and abs(zero.pnl) < 1e-12
        and report.worst_case_pnl <= 0.0 <= report.best_case_pnl
        and agg.gamma > 0.0
        and agg.vega > 0.0
    )
    return ok, f"value={agg.market_value:.6f} worst={report.worst_case_pnl:.4f} best={report.best_case_pnl:.4f}"


def _fq11() -> tuple[bool, str]:
    rets = [0.01, -0.02, 0.015, -0.005, 0.02, -0.03, 0.01, 0.005, -0.01, 0.025]
    m = compute_risk_metrics(rets, risk_free_rate=0.01, periods_per_year=252, var_confidence=0.8)
    expected_total = float(np.prod([1 + x for x in rets]) - 1)
    ok = (
        abs(m.total_return - expected_total) < 1e-12
        and math.isfinite(m.sharpe_ratio)
        and math.isfinite(m.sortino_ratio)
        and 0.0 <= m.max_drawdown < 1.0
        and m.historical_var > 0.0
        and m.historical_cvar >= m.historical_var - 1e-12
    )
    return ok, f"sharpe={m.sharpe_ratio:.4f} sortino={m.sortino_ratio:.4f} maxdd={m.max_drawdown:.4f} var={m.historical_var:.4f} cvar={m.historical_cvar:.4f}"


def _fq12() -> tuple[bool, str]:
    clean = _clean_spec()
    good = validate_strategy_rigor(clean)
    look = validate_strategy_rigor(replace(clean, execution_timestamps=list(clean.signal_timestamps)))
    surv = validate_strategy_rigor(replace(clean, survivorship_bias_audited=False))
    cost = validate_strategy_rigor(replace(clean, slippage_bps=0.0))
    live = validate_strategy_rigor(replace(clean, live_execution=True))
    live_raises = _raises(EnvironmentBoundaryError, lambda: validate_strategy_rigor(replace(clean, live_execution=True), raise_on_live_execution=True))
    ok = (
        good.passed
        and not look.passed and "look_ahead_bias_detected" in look.failures
        and not surv.passed
        and not cost.passed
        and not live.passed and live.live_execution_blocked
        and live_raises
    )
    return ok, f"clean={good.passed} look={look.passed} surv={surv.passed} cost={cost.passed} live={live.passed}"


_SUITE: tuple[tuple[str, str, Callable[[], tuple[bool, str]]], ...] = (
    ("FQ-01", "Black-Scholes exact pricing (Hull)", _fq01),
    ("FQ-02", "Put-call parity < 1e-10", _fq02),
    ("FQ-03", "Finite-difference Delta/Gamma", _fq03),
    ("FQ-04", "Finite-difference Vega/Theta/Rho", _fq04),
    ("FQ-05", "CRR European -> Black-Scholes convergence", _fq05),
    ("FQ-06", "CRR American put early-exercise premium", _fq06),
    ("FQ-07", "CRR American call zero-dividend vs dividend", _fq07),
    ("FQ-08", "Implied volatility round-trip", _fq08),
    ("FQ-09", "IV no-arbitrage bound fail-closed", _fq09),
    ("FQ-10", "Multi-leg portfolio Greeks and 2D stress grid", _fq10),
    ("FQ-11", "Risk metrics (Sharpe/Sortino/MaxDD/VaR/CVaR)", _fq11),
    ("FQ-12", "Anti-illusion rigor gate", _fq12),
)


def run_finance_quant_12_suite() -> FinanceQuantSuiteReport:
    """Run the 12 deterministic Finance-Quant-12 verification tasks."""
    results: list[QuantTaskResult] = []
    for task_id, name, fn in _SUITE:
        try:
            ok, detail = fn()
        except Exception as exc:  # a crashing task is a failed task, never a crash
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(QuantTaskResult(task_id, name, bool(ok), detail))
    passed = sum(r.passed for r in results)
    return FinanceQuantSuiteReport(
        suite="Finance-Quant-12",
        results=tuple(results),
        passed_count=passed,
        total=len(results),
        all_passed=passed == len(results),
        generated_at_et=et_now_iso(),
    )
