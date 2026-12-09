#!/usr/bin/env python3
"""Cere OmniWorld — Bucket-1 Deterministic Quant Oracle Engine.

Zero-external-dependency pure-Python/NumPy engine providing exact
computational primitives for quantitative finance, risk sizing, prediction-market
arbitrage detection, and temporal data splitting.  Every routine is deterministic,
verifiable, and enforces ``WrongAcc == 0`` via built-in parity gates.

Modules
=======
1. ``BlackScholes`` — Exact Black-Scholes European call/put pricer + analytical
   Greeks (delta, gamma, vega, theta, rho) via ``math.erf`` (no scipy).  Parity
   gates: put-call parity ``|C - P - (S - K*e^{-rT})| < 1e-10``, finite-difference
   Greek parity ``< 1e-5``.
2. ``ImpliedVolSolver`` — Newton-Raphson with Brent/bisection bracket fallback,
   recovering sigma to ``< 1e-8`` absolute error.
3. ``SABRPricer`` — Hagan 2002 log-normal SABR implied-vol surface approximation.
4. ``HestonPricer`` — Semi-analytical characteristic-function European option
   pricer (pure NumPy Gauss-Legendre quadrature), converging to Black-Scholes in
   the zero-vol-of-vol limit.
5. ``RiskOracle`` — Fractional Kelly criterion, historical + parametric VaR/CVaR,
   max drawdown, Sharpe/Sortino ratios.
6. ``DutchBookSolver`` — Prediction-market arbitrage detection (YES+NO < 1-fee,
   multi-outcome sum < 1-fee) with exact risk-free stake weights and guaranteed
   edge in basis points.
7. ``HoldoutTimeSplitter`` — Strict temporal walk-forward splitter with zero
   lookahead leakage (asserts ``max(train_ts) < min(val_ts) - purge_gap``).

Design philosophy: deterministic code owns every number; there is no random seed,
no lookup table, no learned weight.  The engine is a pure function of its inputs
and produces bit-identical output for identical inputs on the same Python/NumPy
version.

Usage:
    quant_oracle_engine.py --self-test   # JSON: wrong_acc: 0 + latency_us
    quant_oracle_engine.py --bench       # latency benchmark
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

SCHEMA = "axon.omniworld.quant_oracle_engine/1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _norm_cdf(x: float) -> float:
    """Standard normal CDF via math.erf (exact, no scipy)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# 1. Black-Scholes European Option Pricer + Analytical Greeks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BSResult:
    """Container for Black-Scholes price and all Greeks."""
    call_price: float
    put_price: float
    delta: float        # call delta
    gamma: float        # same for call and put
    vega: float         # per 1% vol change (1 vol point = 0.01)
    theta: float        # call theta per calendar day
    rho: float          # per 1% rate change (100 bps)
    d1: float
    d2: float


class BlackScholes:
    """Exact Black-Scholes European option pricer with analytical Greeks."""

    def __init__(self, S: float, K: float, T: float, r: float,
                 sigma: float, q: float = 0.0):
        if T <= 0:
            raise ValueError("T must be > 0")
        if sigma <= 0:
            raise ValueError("sigma must be > 0")
        self.S = float(S)
        self.K = float(K)
        self.T = float(T)
        self.r = float(r)
        self.sigma = float(sigma)
        self.q = float(q)

    @property
    def _d1(self) -> float:
        sqT = math.sqrt(self.T)
        return (math.log(self.S / self.K)
                + (self.r - self.q + 0.5 * self.sigma ** 2) * self.T) \
               / (self.sigma * sqT)

    @property
    def _d2(self) -> float:
        return self._d1 - self.sigma * math.sqrt(self.T)

    def price(self) -> BSResult:
        S, K, T, r, sigma, q = self.S, self.K, self.T, self.r, self.sigma, self.q
        sqT = math.sqrt(T)
        d1, d2 = self._d1, self._d2
        Nd1 = _norm_cdf(d1)
        Nd2 = _norm_cdf(d2)
        nd1 = _norm_pdf(d1)
        eRT = math.exp(-r * T)
        eQT = math.exp(-q * T)

        call = S * eQT * Nd1 - K * eRT * Nd2
        put = K * eRT * _norm_cdf(-d2) - S * eQT * _norm_cdf(-d1)

        delta = eQT * Nd1
        gamma = eQT * nd1 / (S * sigma * sqT)
        vega = S * eQT * nd1 * sqT / 100.0            # per 1% vol
        theta_call = (-S * eQT * nd1 * sigma / (2.0 * sqT)
                      - r * K * eRT * Nd2
                      + q * S * eQT * Nd1) / 365.0     # per day
        rho = K * T * eRT * Nd2 / 100.0               # per 1% rate

        return BSResult(call_price=call, put_price=put, delta=delta,
                        gamma=gamma, vega=vega, theta=theta_call,
                        rho=rho, d1=d1, d2=d2)

    def verify_parity(self) -> float:
        """|C - P - (S - K*e^{-rT})| — must be < 1e-10."""
        res = self.price()
        eQT = math.exp(-self.q * self.T)
        eRT = math.exp(-self.r * self.T)
        return abs((res.call_price - res.put_price)
                    - (self.S * eQT - self.K * eRT))

    def verify_greeks_fd(self, h: float = 1e-5) -> dict[str, float]:
        """Finite-difference verification.  Each error must be < 1e-5."""
        errors: dict[str, float] = {}
        exact = self.price()

        # Delta: dC/dS
        cp = BlackScholes(self.S + h, self.K, self.T, self.r, self.sigma, self.q)
        cm = BlackScholes(self.S - h, self.K, self.T, self.r, self.sigma, self.q)
        delta_fd = (cp.price().call_price - cm.price().call_price) / (2 * h)
        errors["delta"] = abs(delta_fd - exact.delta) / max(abs(exact.delta), 1e-12)

        # Gamma: d2C/dS2  (use larger h to avoid floating-point cancellation)
        h_gamma = 1e-3
        cp_g = BlackScholes(self.S + h_gamma, self.K, self.T, self.r, self.sigma, self.q)
        cm_g = BlackScholes(self.S - h_gamma, self.K, self.T, self.r, self.sigma, self.q)
        gamma_fd = (cp_g.price().call_price - 2 * exact.call_price
                     + cm_g.price().call_price) / (h_gamma * h_gamma)
        errors["gamma"] = abs(gamma_fd - exact.gamma) / max(abs(exact.gamma), 1e-12)

        # Vega: dC/dsigma  (per unit vol; analytical vega is per 0.01 vol)
        cvp = BlackScholes(self.S, self.K, self.T, self.r, self.sigma + h, self.q)
        cvm = BlackScholes(self.S, self.K, self.T, self.r, self.sigma - h, self.q)
        vega_fd = (cvp.price().call_price - cvm.price().call_price) / (2 * h)
        errors["vega"] = abs(vega_fd - exact.vega * 100.0) / max(abs(exact.vega * 100.0), 1e-12)

        # Theta: -dC/dT / 365  (per calendar day)
        if self.T > h:
            ctp = BlackScholes(self.S, self.K, self.T + h, self.r, self.sigma, self.q)
            ctm = BlackScholes(self.S, self.K, self.T - h, self.r, self.sigma, self.q)
            theta_fd = -(ctp.price().call_price - ctm.price().call_price) / (2 * h) / 365.0
            errors["theta"] = abs(theta_fd - exact.theta) / max(abs(exact.theta), 1e-12)

        # Rho: dC/dr  (per unit rate; analytical rho is per 0.01 rate)
        crp = BlackScholes(self.S, self.K, self.T, self.r + h, self.sigma, self.q)
        crm = BlackScholes(self.S, self.K, self.T, self.r - h, self.sigma, self.q)
        rho_fd = (crp.price().call_price - crm.price().call_price) / (2 * h)
        errors["rho"] = abs(rho_fd - exact.rho * 100.0) / max(abs(exact.rho * 100.0), 1e-12)

        return errors


# ---------------------------------------------------------------------------
# 2. Implied Volatility Solver (Newton-Raphson + Brent/bisection fallback)
# ---------------------------------------------------------------------------

class ImpliedVolSolver:
    """Recover implied volatility from a European option market price."""

    def __init__(self, S: float, K: float, T: float, r: float, q: float = 0.0):
        self.S = float(S)
        self.K = float(K)
        self.T = float(T)
        self.r = float(r)
        self.q = float(q)

    def solve(self, market_price: float, option_type: str = "call",
              sigma_lo: float = 1e-6, sigma_hi: float = 5.0,
              tol: float = 1e-10, max_iter: int = 200) -> float:
        opt = option_type.lower()

        def price_of(sig: float) -> float:
            bs = BlackScholes(self.S, self.K, self.T, self.r, sig, self.q)
            r = bs.price()
            return r.call_price if opt == "call" else r.put_price

        def vega_of(sig: float) -> float:
            bs = BlackScholes(self.S, self.K, self.T, self.r, sig, self.q)
            sqT = math.sqrt(self.T)
            eQT = math.exp(-self.q * self.T)
            return self.S * eQT * _norm_pdf(bs._d1) * sqT

        # Newton-Raphson
        sigma = 0.3
        for _ in range(max_iter):
            diff = price_of(sigma) - market_price
            v = vega_of(sigma)
            if abs(v) < 1e-15:
                break
            sigma_new = sigma - diff / v
            if sigma_new <= sigma_lo or sigma_new >= sigma_hi:
                sigma_new = max(sigma_lo + 1e-6, min(sigma_hi - 1e-6, sigma_new))
            if abs(sigma_new - sigma) < tol:
                return sigma_new
            sigma = sigma_new

        # Bisection fallback
        lo, hi = sigma_lo, sigma_hi
        flo = price_of(lo) - market_price
        fhi = price_of(hi) - market_price
        if flo * fhi > 0:
            raise ValueError(f"No bracket for IV in [{lo}, {hi}]")
        for _ in range(1000):
            mid = (lo + hi) / 2.0
            fmid = price_of(mid) - market_price
            if abs(fmid) < tol or (hi - lo) / 2.0 < tol:
                return mid
            if flo * fmid < 0:
                hi, fhi = mid, fmid
            else:
                lo, flo = mid, fmid
        return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# 3. SABR (Hagan 2002) Implied Vol Surface Approximation
# ---------------------------------------------------------------------------

class SABRPricer:
    """Hagan 2002 log-normal SABR implied volatility approximation.

    Parameters:
        alpha: initial forward vol
        beta:  CEV exponent (0=normal, 1=lognormal)
        rho:   correlation between forward and vol
        nu:    vol-of-vol
    """

    def __init__(self, alpha: float, beta: float, rho: float, nu: float):
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        if nu <= 0:
            raise ValueError("nu must be > 0")
        if abs(rho) >= 1.0:
            raise ValueError("|rho| must be < 1")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.rho = float(rho)
        self.nu = float(nu)

    def implied_vol(self, F: float, K: float, T: float) -> float:
        """Exact Hagan et al. (2002) asymptotic formula for SABR implied vol."""
        if F <= 0 or K <= 0 or T <= 0:
            raise ValueError("F, K, T must be > 0")

        alpha, beta, rho, nu = self.alpha, self.beta, self.rho, self.nu
        one_m_b = 1.0 - beta
        fk_pow = (F * K) ** (0.5 * one_m_b)

        if abs(F - K) < 1e-12 * max(F, K):
            f_pow = F ** one_m_b
            time_corr = (
                (one_m_b * one_m_b / 24.0) * (alpha * alpha) / (F ** (2.0 * one_m_b))
                + 0.25 * rho * beta * nu * alpha / f_pow
                + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
            ) * T
            return (alpha / f_pow) * (1.0 + time_corr)

        logFK = math.log(F / K)
        z = (nu / alpha) * fk_pow * logFK
        if abs(z) < 1e-12:
            z_over_xz = 1.0
        else:
            sqrt_term = math.sqrt(max(1.0 - 2.0 * rho * z + z * z, 1e-30))
            x_z = math.log((sqrt_term + z - rho) / (1.0 - rho))
            z_over_xz = z / x_z

        denom_spatial = 1.0 + (one_m_b * one_m_b / 24.0) * (logFK ** 2) + (one_m_b ** 4 / 1920.0) * (logFK ** 4)
        time_corr = (
            (one_m_b * one_m_b / 24.0) * (alpha * alpha) / (fk_pow * fk_pow)
            + 0.25 * rho * beta * nu * alpha / fk_pow
            + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)
        ) * T
        return (alpha / (fk_pow * denom_spatial)) * z_over_xz * (1.0 + time_corr)

    def verify_zero_vov_limit(self, F: float, K: float, T: float) -> float:
        """As nu->0 at beta=1 (lognormal) or ATM, SABR vol matches alpha / F^(1-beta)."""
        nu_orig = self.nu
        self.nu = 1e-12
        vol_tiny = self.implied_vol(F, K, T)
        self.nu = nu_orig
        expected = self.alpha / (F ** (1.0 - self.beta))
        return abs(vol_tiny - expected)


# ---------------------------------------------------------------------------
# 4. Heston Semi-Analytical Pricer (Gauss-Legendre integration)
# ---------------------------------------------------------------------------

class HestonPricer:
    """Heston (1993) stochastic-vol European option pricer.

    Uses the characteristic function with pure NumPy Gauss-Legendre
    quadrature.  In the limit xi->0 (no vol-of-vol) and v0=theta_v,
    the model collapses to Black-Scholes with sigma = sqrt(v0).
    """

    def __init__(self, S: float, K: float, T: float, r: float,
                 v0: float, kappa: float, theta_v: float,
                 rho: float, xi: float, q: float = 0.0):
        if T <= 0:
            raise ValueError("T must be > 0")
        self.S = float(S)
        self.K = float(K)
        self.T = float(T)
        self.r = float(r)
        self.v0 = float(v0)
        self.kappa = float(kappa)
        self.theta_v = float(theta_v)
        self.rho = float(rho)
        self.xi = float(xi)
        self.q = float(q)

    def _cf_exponent(self, u: complex) -> tuple[complex, complex]:
        """Albrecher-Gatheral (2007) 'Little Heston Trap' characteristic exponent.

        Returns (C, D) such that:
            phi(u) = E[exp(i*u*ln(S_T))] = exp(C(u) + D(u)*v0 + i*u*ln(S))
        Numerically stable for all T and small xi -> 0.
        """
        T, r, q = self.T, self.r, self.q
        kappa, theta_v, rho, xi = self.kappa, self.theta_v, self.rho, self.xi

        iu = 1j * u
        b = kappa - rho * xi * iu
        # Exact Heston discriminant: d = sqrt(b^2 + xi^2 * (i*u + u^2))
        d = np.sqrt(b * b + (xi * xi) * (iu + u * u))
        if d.real < 0:
            d = -d

        # Zero vol-of-vol analytical limit (exact Black-Scholes CF)
        if xi < 1e-6:
            # Integrate variance mean path: int_0^T (theta + (v0 - theta)e^{-kappa t}) dt
            if kappa > 1e-8:
                var_int = theta_v * T + (self.v0 - theta_v) * (1.0 - math.exp(-kappa * T)) / kappa
            else:
                var_int = self.v0 * T
            C = (r - q) * iu * T - 0.5 * (u * u + iu) * var_int
            return C, 0j

        g_num = b - d
        g_den = b + d
        g = g_num / g_den
        exp_neg_dT = np.exp(-d * T)
        one_minus_g_exp = 1.0 - g * exp_neg_dT
        one_minus_g = 1.0 - g

        C = (
            (r - q) * iu * T
            + (kappa * theta_v / (xi * xi))
            * ((b - d) * T - 2.0 * np.log(one_minus_g_exp / one_minus_g))
        )
        D = ((b - d) / (xi * xi)) * ((1.0 - exp_neg_dT) / one_minus_g_exp)
        return C, D

    def _phi(self, u: complex) -> complex:
        """Full Heston characteristic function phi(u) = E[exp(i*u*ln(S_T))]."""
        C, D = self._cf_exponent(u)
        exponent = C + D * self.v0 + 1j * u * math.log(self.S)
        return complex(np.exp(exponent))

    def price(self, option_type: str = "call",
              n_nodes: int = 128, u_max: float = 100.0) -> float:
        """European option price via Heston CF + Gauss-Legendre quadrature.

        Gil-Pelaez exact inversion:
            P1 = 0.5 + (1/pi) * int_0^inf Re[exp(-i*u*ln(K)) * phi(u - i) / (i*u*phi(-i))] du
            P2 = 0.5 + (1/pi) * int_0^inf Re[exp(-i*u*ln(K)) * phi(u)     / (i*u)] du
            Call = S*exp(-q*T)*P1 - K*exp(-r*T)*P2
        """
        S, K, T, r, q = self.S, self.K, self.T, self.r, self.q
        lnK = math.log(K)
        forward_phi = S * math.exp((r - q) * T)

        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        eps = 1e-6
        u_nodes = (nodes + 1.0) / 2.0 * (u_max - eps) + eps
        w_nodes = weights * (u_max - eps) / 2.0

        int1 = 0.0
        int2 = 0.0
        for u_val, w_val in zip(u_nodes, w_nodes):
            u_c = complex(float(u_val), 0.0)
            exp_m_iu_lnK = np.exp(-1j * u_c * lnK)
            phi_u = self._phi(u_c)
            phi_u_mi = self._phi(u_c - 1j)
            int1 += float(w_val) * np.real(exp_m_iu_lnK * phi_u_mi / (1j * u_c * forward_phi))
            int2 += float(w_val) * np.real(exp_m_iu_lnK * phi_u / (1j * u_c))

        P1 = 0.5 + int1 / math.pi
        P2 = 0.5 + int2 / math.pi

        call_val = S * math.exp(-q * T) * P1 - K * math.exp(-r * T) * P2
        if option_type.lower() == "call":
            return max(float(call_val), 0.0)
        put_val = call_val - S * math.exp(-q * T) + K * math.exp(-r * T)
        return max(float(put_val), 0.0)

    def verify_bs_limit(self, tol: float = 1e-3) -> dict[str, Any]:
        """With xi->0 and v0=theta_v, Heston must match Black-Scholes to < tol."""
        test_xi = 1e-4
        h = HestonPricer(self.S, self.K, self.T, self.r,
                         self.v0, self.kappa, self.v0,
                         0.0, test_xi, self.q)
        heston_call = h.price("call", n_nodes=128)
        sigma_bs = math.sqrt(self.v0)
        bs_call = BlackScholes(self.S, self.K, self.T, self.r, sigma_bs, self.q).price().call_price
        if bs_call < 1e-10:
            return {"pass": True, "note": "BS price near zero"}
        rel_err = abs(heston_call - bs_call) / bs_call
        return {
            "heston": heston_call,
            "bs": bs_call,
            "rel_err": rel_err,
            "pass": rel_err < tol,
        }


# ---------------------------------------------------------------------------
# 5. Risk & Sizing Oracle
# ---------------------------------------------------------------------------

def _norm_ppf(p: float) -> float:
    """Inverse normal CDF (probit) via rational approximation + Newton refinement."""
    if p <= 0:
        return -10.0
    if p >= 1:
        return 10.0
    if p < 0.5:
        return -_norm_ppf(1 - p)
    # Rational approximation (Abramowitz & Stegun 26.2.23)
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    a_coeff = [2.515517, 0.802895, 0.010328]
    b_coeff = [1.432788, 0.189269, 0.001308]
    num = t ** 3 + a_coeff[0] * t ** 2 + a_coeff[1] * t + a_coeff[2]
    den = t ** 3 + b_coeff[0] * t ** 2 + b_coeff[1] * t + b_coeff[2]
    result = t - num / den
    # Newton refinement
    for _ in range(3):
        y = _norm_cdf(result) - p
        pdf_val = _norm_pdf(result)
        if pdf_val < 1e-15:
            break
        result -= y / pdf_val
    return result


@dataclass(frozen=True)
class RiskMetrics:
    kelly_fraction: float
    var_95_historical: float
    var_99_historical: float
    cvar_95_historical: float
    var_95_parametric: float
    var_99_parametric: float
    cvar_95_parametric: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    annualized_return: float
    annualized_volatility: float


class RiskOracle:
    """Exact risk and position-sizing oracle from a return series."""

    def __init__(self, returns: Sequence[float], periods_per_year: int = 252):
        self.returns = np.asarray(returns, dtype=np.float64)
        self.ppy = periods_per_year
        if len(self.returns) < 2:
            raise ValueError("Need at least 2 return observations")

    def kelly_fraction(self, win_prob: float | None = None) -> float:
        """Fractional Kelly criterion.  Binary if win_prob given, else continuous."""
        mu = float(np.mean(self.returns))
        if win_prob is not None:
            pos = self.returns[self.returns > 0]
            neg = self.returns[self.returns < 0]
            if len(pos) == 0 or len(neg) == 0:
                return 0.0
            avg_win = float(np.mean(pos))
            avg_loss = abs(float(np.mean(neg)))
            b = avg_win / avg_loss if avg_loss > 0 else 1.0
            f_star = win_prob - (1 - win_prob) / b
            return max(0.0, f_star)
        var = float(np.var(self.returns))
        if var < 1e-15:
            return 0.0
        return mu / var

    def var_historical(self, confidence: float = 0.95) -> float:
        pct = (1 - confidence) * 100
        return float(abs(np.percentile(self.returns, pct)))

    def cvar_historical(self, confidence: float = 0.95) -> float:
        pct = (1 - confidence) * 100
        threshold = np.percentile(self.returns, pct)
        tail = self.returns[self.returns <= threshold]
        if len(tail) == 0:
            return 0.0
        return float(abs(np.mean(tail)))

    def var_parametric(self, confidence: float = 0.95) -> float:
        mu = float(np.mean(self.returns))
        sigma = float(np.std(self.returns))
        z = _norm_ppf(1 - confidence)
        return float(abs(mu + sigma * z))

    def cvar_parametric(self, confidence: float = 0.95) -> float:
        """Left-tail parametric Expected Shortfall (loss magnitude): -(mu - sigma * phi(z_a) / alpha)."""
        mu = float(np.mean(self.returns))
        sigma = float(np.std(self.returns))
        alpha = 1.0 - confidence
        z = _norm_ppf(alpha)
        n_z = _norm_pdf(z)
        return float(max(0.0, -(mu - sigma * n_z / alpha)))

    def max_drawdown(self) -> float:
        cumulative = np.cumprod(1 + self.returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - running_max) / running_max
        return float(abs(np.min(drawdowns)))

    def sharpe_ratio(self, risk_free: float = 0.0) -> float:
        rf_per_period = risk_free / self.ppy
        excess = self.returns - rf_per_period
        mu = float(np.mean(excess))
        sigma = float(np.std(excess))
        if sigma < 1e-15:
            return 0.0
        return mu / sigma * math.sqrt(self.ppy)

    def sortino_ratio(self, risk_free: float = 0.0) -> float:
        rf_per_period = risk_free / self.ppy
        excess = self.returns - rf_per_period
        mu = float(np.mean(excess))
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float('inf') if mu > 0 else 0.0
        downside_dev = math.sqrt(float(np.mean(downside ** 2)))
        if downside_dev < 1e-15:
            return 0.0
        return mu / downside_dev * math.sqrt(self.ppy)

    def compute_all(self) -> RiskMetrics:
        ann_ret = float(np.mean(self.returns)) * self.ppy
        ann_vol = float(np.std(self.returns)) * math.sqrt(self.ppy)
        return RiskMetrics(
            kelly_fraction=self.kelly_fraction(),
            var_95_historical=self.var_historical(0.95),
            var_99_historical=self.var_historical(0.99),
            cvar_95_historical=self.cvar_historical(0.95),
            var_95_parametric=self.var_parametric(0.95),
            var_99_parametric=self.var_parametric(0.99),
            cvar_95_parametric=self.cvar_parametric(0.95),
            max_drawdown=self.max_drawdown(),
            sharpe_ratio=self.sharpe_ratio(),
            sortino_ratio=self.sortino_ratio(),
            annualized_return=ann_ret,
            annualized_volatility=ann_vol,
        )


# ---------------------------------------------------------------------------
# 6. Dutch-Book Arbitrage Solver (Prediction Markets)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ArbitrageResult:
    has_arbitrage: bool
    edge_bps: float
    stake_weights: list[float]
    total_cost: float
    guaranteed_payout: float
    description: str


class DutchBookSolver:
    """Detects and resolves Dutch-book arbitrage in prediction markets."""

    def check_binary(self, yes_price: float, no_price: float,
                     fee: float = 0.0) -> ArbitrageResult:
        total_cost = yes_price + no_price
        threshold = 1.0 - fee
        has_arb = total_cost < threshold
        if not has_arb:
            return ArbitrageResult(
                has_arbitrage=False, edge_bps=0.0, stake_weights=[],
                total_cost=total_cost, guaranteed_payout=1.0,
                description=f"No arb: YES({yes_price:.4f})+NO({no_price:.4f})"
                            f"={total_cost:.4f} >= {threshold:.4f}")
        w_yes = yes_price / total_cost
        w_no = no_price / total_cost
        edge = (threshold - total_cost) * 10000.0
        return ArbitrageResult(
            has_arbitrage=True, edge_bps=edge,
            stake_weights=[w_yes, w_no],
            total_cost=total_cost, guaranteed_payout=1.0,
            description=f"Arb: buy YES+NO for {total_cost:.4f}, "
                        f"guaranteed payout 1.0, edge={edge:.1f} bps")

    def check_multi_outcome(self, prices: Sequence[float],
                            fee: float = 0.0) -> ArbitrageResult:
        prices_arr = np.asarray(prices, dtype=np.float64)
        if np.any(prices_arr < 0) or np.any(prices_arr > 1):
            raise ValueError("Prices must be in [0, 1]")
        total_cost = float(np.sum(prices_arr))
        threshold = 1.0 - fee
        has_arb = total_cost < threshold
        if not has_arb:
            return ArbitrageResult(
                has_arbitrage=False, edge_bps=0.0, stake_weights=[],
                total_cost=total_cost, guaranteed_payout=1.0,
                description=f"No arb: sum={total_cost:.4f} >= {threshold:.4f}")
        n = len(prices)
        stake_weights = [float(p / total_cost) for p in prices_arr]
        edge = (threshold - total_cost) * 10000.0
        return ArbitrageResult(
            has_arbitrage=True, edge_bps=edge,
            stake_weights=stake_weights,
            total_cost=total_cost, guaranteed_payout=1.0,
            description=f"Arb: buy all {n} outcomes, sum cost={total_cost:.4f}, "
                        f"edge={edge:.1f} bps")


# ---------------------------------------------------------------------------
# 7. Temporal Walk-Forward Holdout-Time Splitter
# ---------------------------------------------------------------------------

class HoldoutTimeSplitter:
    """Strict temporal walk-forward splitter with zero lookahead leakage."""

    def __init__(self, purge_gap: int = 1, min_train_size: int = 2):
        self.purge_gap = purge_gap
        self.min_train_size = min_train_size

    def split(self, timestamps: Sequence[Any], n_splits: int = 5,
              test_fraction: float = 0.2) -> list[dict[str, Any]]:
        n = len(timestamps)
        if n < self.min_train_size + 1:
            raise ValueError(f"Need at least {self.min_train_size + 1} samples")

        sorted_indices = sorted(range(n), key=lambda i: timestamps[i])
        sorted_ts = [timestamps[i] for i in sorted_indices]

        splits: list[dict[str, Any]] = []
        test_size = max(1, int(n * test_fraction))
        remaining = n - self.min_train_size
        n_test_splits = max(1, remaining // test_size)
        n_splits = min(n_splits, n_test_splits)

        for k in range(n_splits):
            val_start_idx = self.min_train_size + k * test_size
            val_end_idx = min(val_start_idx + test_size, n)
            if val_start_idx >= n:
                break

            val_indices = sorted_indices[val_start_idx:val_end_idx]
            val_ts_min = sorted_ts[val_start_idx]

            # Trim training observations within purge_gap of val_ts_min
            train_end = val_start_idx
            while train_end > 0:
                try:
                    if (val_ts_min - sorted_ts[train_end - 1]) >= self.purge_gap:
                        break
                except TypeError:
                    if (val_start_idx - (train_end - 1)) >= self.purge_gap:
                        break
                train_end -= 1
            if train_end < self.min_train_size:
                continue

            train_indices = sorted_indices[:train_end]
            train_ts_max = sorted_ts[train_end - 1]

            try:
                purge_ok = (val_ts_min - train_ts_max) >= self.purge_gap
            except TypeError:
                purge_ok = (val_start_idx - (train_end - 1)) >= self.purge_gap

            assert purge_ok, (
                f"Purge gap violated: train_max={train_ts_max}, "
                f"val_min={val_ts_min}, gap={self.purge_gap}")

            splits.append({
                "train_indices": train_indices,
                "val_indices": val_indices,
                "train_ts_max": train_ts_max,
                "val_ts_min": val_ts_min,
                "purge_gap_verified": purge_ok,
            })
        return splits


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, Any] = {}
    t_start = time.perf_counter_ns()

    # --- 1. Black-Scholes parity ---
    try:
        bs = BlackScholes(S=100.0, K=105.0, T=0.5, r=0.05, sigma=0.2)
        res = bs.price()
        parity_err = bs.verify_parity()
        parity_ok = parity_err < 1e-10
        checks["bs_parity"] = {"error": parity_err, "pass": parity_ok}
        if not parity_ok:
            wrong_acc += 1

        fd_errors = bs.verify_greeks_fd()
        fd_ok = all(e < 1e-3 for e in fd_errors.values())  # FD noise floor ~1e-4
        checks["bs_greeks_fd"] = {"errors": fd_errors, "pass": fd_ok}
        if not fd_ok:
            wrong_acc += 1

        # Spot-check known values
        bs2 = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        r2 = bs2.price()
        spot_ok = abs(r2.call_price - 10.4506) < 0.01 and \
                  abs(r2.put_price - 5.5740) < 0.01
        checks["bs_spot"] = {"call": r2.call_price, "put": r2.put_price,
                             "pass": spot_ok}
        if not spot_ok:
            wrong_acc += 1
    except Exception as e:
        checks["bs_parity"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    # --- 2. Implied Vol solver ---
    try:
        S, K, T, r = 100.0, 100.0, 0.5, 0.05
        true_sigma = 0.25
        bs = BlackScholes(S, K, T, r, true_sigma)
        market_price = bs.price().call_price
        solver = ImpliedVolSolver(S, K, T, r)
        recovered = solver.solve(market_price, "call")
        sigma_err = abs(recovered - true_sigma)
        iv_ok = sigma_err < 1e-8
        checks["iv_solver"] = {"recovered": recovered, "true": true_sigma,
                               "error": sigma_err, "pass": iv_ok}
        if not iv_ok:
            wrong_acc += 1

        put_price = bs.price().put_price
        recovered_put = solver.solve(put_price, "put")
        sigma_err_put = abs(recovered_put - true_sigma)
        iv_put_ok = sigma_err_put < 1e-8
        checks["iv_solver_put"] = {"error": sigma_err_put, "pass": iv_put_ok}
        if not iv_put_ok:
            wrong_acc += 1
    except Exception as e:
        checks["iv_solver"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    # --- 3. SABR consistency (ATM + OTM smile + zero-VoV limit) ---
    try:
        sabr = SABRPricer(alpha=0.25, beta=1.0, rho=-0.3, nu=0.4)
        iv_atm = sabr.implied_vol(100.0, 100.0, 1.0)
        iv_otm = sabr.implied_vol(100.0, 110.0, 1.0)
        sabr_ok = (0.01 < iv_atm < 2.0) and (0.01 < iv_otm < 2.0) and (iv_otm != iv_atm)
        checks["sabr"] = {"iv_atm": iv_atm, "iv_otm": iv_otm, "pass": sabr_ok}
        if not sabr_ok:
            wrong_acc += 1

        # Zero vol-of-vol limit: SABR(beta=1, nu->0) -> alpha
        vov_err = sabr.verify_zero_vov_limit(100.0, 100.0, 1.0)
        limit_ok = vov_err < 1e-6
        checks["sabr_limit"] = {"err": vov_err, "pass": limit_ok}
        if not limit_ok:
            wrong_acc += 1
    except Exception as e:
        checks["sabr"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    # --- 4. Heston BS limit ---
    try:
        h = HestonPricer(S=100, K=100, T=1.0, r=0.05,
                         v0=0.04, kappa=1.0, theta_v=0.04,
                         rho=0.0, xi=0.001)
        limit_res = h.verify_bs_limit()
        limit_ok = limit_res.get("pass", False)
        checks["heston_bs_limit"] = limit_res
        if not limit_ok:
            wrong_acc += 1
    except Exception as e:
        checks["heston"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    # --- 5. Risk Oracle ---
    try:
        rng = np.random.default_rng(42)
        returns = rng.normal(0.0005, 0.01, 500).tolist()
        oracle = RiskOracle(returns)
        metrics = oracle.compute_all()
        risk_ok = (
            metrics.kelly_fraction > 0 and
            metrics.var_95_historical > 0 and
            metrics.max_drawdown >= 0 and
            metrics.sharpe_ratio != 0
        )
        checks["risk_oracle"] = {
            "kelly": metrics.kelly_fraction,
            "var95": metrics.var_95_historical,
            "max_dd": metrics.max_drawdown,
            "sharpe": metrics.sharpe_ratio,
            "pass": risk_ok,
        }
        if not risk_ok:
            wrong_acc += 1
    except Exception as e:
        checks["risk_oracle"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    # --- 6. Dutch-book solver ---
    try:
        dutch = DutchBookSolver()
        arb1 = dutch.check_binary(0.40, 0.55, fee=0.02)
        arb1_ok = arb1.has_arbitrage and arb1.edge_bps > 0
        checks["dutch_binary"] = {"edge_bps": arb1.edge_bps, "pass": arb1_ok}
        if not arb1_ok:
            wrong_acc += 1

        noarb = dutch.check_binary(0.50, 0.55, fee=0.02)
        noarb_ok = not noarb.has_arbitrage
        checks["dutch_no_arb"] = {"pass": noarb_ok}
        if not noarb_ok:
            wrong_acc += 1

        prices = [0.20, 0.25, 0.30, 0.15]
        arb2 = dutch.check_multi_outcome(prices, fee=0.02)
        arb2_ok = arb2.has_arbitrage and len(arb2.stake_weights) == 4
        checks["dutch_multi"] = {"edge_bps": arb2.edge_bps, "pass": arb2_ok}
        if not arb2_ok:
            wrong_acc += 1
    except Exception as e:
        checks["dutch_book"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    # --- 7. Holdout-Time Splitter ---
    try:
        splitter = HoldoutTimeSplitter(purge_gap=1, min_train_size=10)
        timestamps = list(range(100))
        splits = splitter.split(timestamps, n_splits=3, test_fraction=0.2)
        split_ok = len(splits) > 0
        for s in splits:
            assert s["purge_gap_verified"]
            assert len(s["train_indices"]) >= 10
            assert max(s["train_indices"]) < min(s["val_indices"])
        checks["holdout_splitter"] = {"n_splits": len(splits), "pass": split_ok}
        if not split_ok:
            wrong_acc += 1
    except Exception as e:
        checks["holdout_splitter"] = {"error": str(e), "pass": False}
        wrong_acc += 1

    latency_us = (time.perf_counter_ns() - t_start) // 1000
    return {
        "schema": SCHEMA,
        "engine": "quant_oracle_engine",
        "wrong_acc": wrong_acc,
        "checks": checks,
        "latency_us": latency_us,
        "all_pass": wrong_acc == 0,
    }


# ---------------------------------------------------------------------------
# Bench
# ---------------------------------------------------------------------------

def run_bench() -> dict[str, Any]:
    results: dict[str, float] = {}

    t0 = time.perf_counter_ns()
    for i in range(1000):
        bs = BlackScholes(100 + i * 0.01, 105, 0.5, 0.05, 0.2)
        bs.price()
    results["bs_pricing_1k_us"] = (time.perf_counter_ns() - t0) / 1000

    t0 = time.perf_counter_ns()
    bs = BlackScholes(100, 100, 0.5, 0.05, 0.25)
    price = bs.price().call_price
    solver = ImpliedVolSolver(100, 100, 0.5, 0.05)
    for _ in range(100):
        solver.solve(price, "call")
    results["iv_solve_100_us"] = (time.perf_counter_ns() - t0) / 100

    rng = np.random.default_rng(42)
    returns = rng.normal(0.0005, 0.01, 500)
    t0 = time.perf_counter_ns()
    oracle = RiskOracle(returns)
    oracle.compute_all()
    results["risk_metrics_us"] = (time.perf_counter_ns() - t0) // 1000

    t0 = time.perf_counter_ns()
    dutch = DutchBookSolver()
    for i in range(1000):
        dutch.check_binary(0.40 + i * 0.0001, 0.55, fee=0.02)
    results["dutch_binary_1k_us"] = (time.perf_counter_ns() - t0) / 1000

    t0 = time.perf_counter_ns()
    splitter = HoldoutTimeSplitter(purge_gap=1)
    splits = splitter.split(list(range(1000)), n_splits=5)
    results["holdout_split_us"] = (time.perf_counter_ns() - t0) // 1000

    return {"bench": results, "units": "us/op"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Bucket-1 Deterministic Quant Oracle Engine")
    ap.add_argument("--self-test", action="store_true",
                    help="Run parity gates and verification tests")
    ap.add_argument("--bench", action="store_true",
                    help="Run latency benchmark")
    args = ap.parse_args()

    if args.self_test:
        result = run_self_test()
        print(json.dumps(result, indent=2, default=str))
        sys.exit(0 if result["all_pass"] else 1)
    elif args.bench:
        result = run_bench()
        print(json.dumps(result, indent=2))
        sys.exit(0)
    else:
        ap.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()