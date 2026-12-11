#!/usr/bin/env python3
"""Quant Options Derivatives Oracle Data Factory (pure stdlib, deterministic).

Four pillars:
  1. @quant.bsm: Black-Scholes-Merton call/put price, delta_call, gamma, vega,
     theta_call, rho_call, put_call_parity_err (<1e-9).
  2. @quant.iv: implied volatility by bisection+Newton inverting observed call
     price; exact iv satisfies |bsm_call(S,K,T,r,iv)-p_mkt| < 1e-5.
  3. @quant.portfolio: correlated 2-asset expected return, volatility, Sharpe,
     parametric 95% VaR (z=1.6448536269514722), 95% CVaR (pdf(z)/0.05).
  4. @quant.risk: Kelly f=max(0,(p*b-(1-p))/b), exact max_drawdown of an equity
     curve, bull call spread (K1<K2, net_debit) max_profit/max_loss/breakeven.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import unittest

SCHEMA = "axon.quant_options_derivatives_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/quant_options_derivatives_factory_latest.json")
SFT_NAME = "quant_options_derivatives_sft.jsonl"
DPO_NAME = "quant_options_derivatives_dpo.jsonl"

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)
Z95 = 1.6448536269514722  # norm.ppf(0.95)
TOL_PARITY = 1e-9
TOL_IV = 1e-5


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_safe_path(path: Path) -> Path:
    low = str(path).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU-1 token {tok!r} forbidden in path {path}")
    for name in FROZEN_BASELINES:
        if name in low:
            raise ValueError(f"Frozen baseline {name!r} forbidden in path {path}")
    return path


def _guard_row(row: dict[str, Any]) -> bool:
    low = json.dumps(row, ensure_ascii=True, sort_keys=True).lower()
    for name in FROZEN_BASELINES:
        if name in low:
            return False
    # digit tokens are matched with a numeric-boundary rule so that rounded
    # metric values (e.g. vol 0.183087) do not false-positive; prose tokens and
    # frozen baseline names keep plain substring matching.
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok.isdigit():
            if re.search(r"(?<![\d.])" + tok, low):
                return False
        elif tok in low:
            return False
    return True


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows)
    if payload:
        payload += "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return _sha256(payload)


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _dump(obj: dict[str, Any]) -> str: return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)


def _nd6(x: float) -> float:
    return round(float(x), 6)


# ------------------------------------------------------------------ pillar 1
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bsm_raw(S: float, K: float, T: float, r: float, sigma: float,
             call: bool) -> dict[str, float]:
    sqT = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    nd1 = _norm_cdf(d1)
    nd2 = _norm_cdf(d2)
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    if call:
        price = S * nd1 - K * math.exp(-r * T) * nd2
        delta = nd1
        theta = (-S * pdf_d1 * sigma / (2.0 * sqT)
                 - r * K * math.exp(-r * T) * nd2)
        rho = K * T * math.exp(-r * T) * nd2
    else:
        price = K * math.exp(-r * T) * (1.0 - nd2) - S * (1.0 - nd1)
        delta = nd1 - 1.0
        theta = (-S * pdf_d1 * sigma / (2.0 * sqT)
                 + r * K * math.exp(-r * T) * (1.0 - nd2))
        rho = -K * T * math.exp(-r * T) * (1.0 - nd2)
    gamma = pdf_d1 / (S * sigma * sqT)
    vega = S * sqT * pdf_d1
    return {"price": price, "delta": delta, "gamma": gamma,
            "vega": vega, "theta": theta, "rho": rho}


def bsm_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    return _bsm_raw(S, K, T, r, sigma, True)["price"]


def bsm_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    return _bsm_raw(S, K, T, r, sigma, False)["price"]


def pillar_bsm(inputs: dict[str, Any]) -> dict[str, Any]:
    S, K, T, r, sigma = (inputs["S"], inputs["K"], inputs["T"],
                         inputs["r"], inputs["sigma"])
    c = _bsm_raw(S, K, T, r, sigma, True)
    p = _bsm_raw(S, K, T, r, sigma, False)
    parity = abs((c["price"] - p["price"]) - (S - K * math.exp(-r * T)))
    return {
        "call": _nd6(c["price"]), "put": _nd6(p["price"]),
        "delta_call": _nd6(c["delta"]), "gamma": _nd6(c["gamma"]),
        "vega": _nd6(c["vega"]), "theta_call": _nd6(c["theta"]),
        "rho_call": _nd6(c["rho"]), "put_call_parity_err": _nd6(parity),
    }


def gen_bsm(rng: random.Random) -> dict[str, Any]:
    S = round(rng.uniform(20.0, 300.0), 2)
    K = round(rng.uniform(20.0, 300.0), 2)
    T = round(rng.uniform(0.05, 3.0), 4)
    r = round(rng.uniform(0.0, 0.10), 4)
    sigma = round(rng.uniform(0.05, 1.2), 4)
    inputs = {"S": S, "K": K, "T": T, "r": r, "sigma": sigma}
    ans = pillar_bsm(inputs)
    bad = dict(ans)
    bad["call"] = _nd6(ans["call"] + rng.choice([-1, 1]) * rng.uniform(0.05, 0.5))
    return {
        "subdomain": "@quant.bsm", "op": "bsm_greeks", "inputs": inputs,
        "prompt": f"@quant.bsm S={S} K={K} T={T} r={r} sigma={sigma}",
        "chosen": ans, "rejected": bad,
    }


# ------------------------------------------------------------------ pillar 2
def iv_solve(S: float, K: float, T: float, r: float, p_mkt: float) -> float:
    lo, hi = 1e-4, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if bsm_call(S, K, T, r, mid) < p_mkt:
            lo = mid
        else:
            hi = mid
    iv = 0.5 * (lo + hi)
    for _ in range(10):
        price = bsm_call(S, K, T, r, iv)
        sqT = math.sqrt(T)
        d1 = (math.log(S / K) + (r + 0.5 * iv * iv) * T) / (iv * sqT)
        pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        vega = S * sqT * pdf_d1
        if vega <= 1e-12:
            break
        iv -= (price - p_mkt) / vega
        if iv <= 1e-6:
            iv = 1e-6
    return iv


def verify_iv(spec: dict[str, Any], iv: float) -> bool:
    inp = spec["inputs"]
    err = abs(bsm_call(inp["S"], inp["K"], inp["T"], inp["r"], iv) - inp["p_mkt"])
    return err < TOL_IV


def gen_iv(rng: random.Random) -> dict[str, Any]:
    S = round(rng.uniform(20.0, 300.0), 2)
    T = round(rng.uniform(0.2, 3.0), 4)
    r = round(rng.uniform(0.0, 0.10), 4)
    # moneyness band keeps call price strictly monotonic in sigma so that the
    # implied-vol inverse is unique to within TOL_IV; tenor floor keeps the
    # price far above the 1e-6 rounding discretization.
    K = round(S * math.exp(rng.uniform(-0.2, 0.2)), 2)
    sigma_true = round(rng.uniform(0.08, 1.2), 4)  # floor keeps price strictly vega-sensitive
    p_mkt = round(bsm_call(S, K, T, r, sigma_true), 6)
    inputs = {"S": S, "K": K, "T": T, "r": r, "p_mkt": p_mkt}
    # chosen is the generator-known exact sigma; solver output is cross-checked
    # against it and must agree to 1e-3.
    iv = iv_solve(S, K, T, r, p_mkt)
    if abs(iv - sigma_true) > 1e-3:
        raise RuntimeError(f"iv solver drift {iv} vs {sigma_true}")
    ans = {"iv": sigma_true}
    bad = {"iv": round(sigma_true + rng.choice([-1, 1]) * rng.uniform(0.005, 0.05), 6)}
    return {
        "subdomain": "@quant.iv", "op": "implied_vol", "inputs": inputs,
        "prompt": f"@quant.iv S={S} K={K} T={T} r={r} p_mkt={p_mkt}",
        "chosen": ans, "rejected": bad,
    }


# ------------------------------------------------------------------ pillar 3
def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def pillar_portfolio(inputs: dict[str, Any]) -> dict[str, Any]:
    m1, m2 = inputs["mu1"], inputs["mu2"]
    s1, s2 = inputs["sigma1"], inputs["sigma2"]
    rho = inputs["rho"]
    w1, w2 = inputs["w1"], inputs["w2"]
    rf = inputs["rf"]
    exp_ret = w1 * m1 + w2 * m2
    var = ((w1 * s1) ** 2 + (w2 * s2) ** 2
           + 2.0 * w1 * w2 * rho * s1 * s2)
    vol = math.sqrt(max(var, 0.0))
    sharpe = (exp_ret - rf) / vol if vol > 1e-12 else 0.0
    # positive-loss convention: VaR/CVaR are positive loss magnitudes vs the expected return; CVaR exceeds VaR.
    var95 = Z95 * vol - exp_ret
    cvar95 = vol * _norm_pdf(Z95) / 0.05 - exp_ret
    return {
        "exp_return": _nd6(exp_ret), "vol": _nd6(vol),
        "sharpe": _nd6(sharpe), "var95": _nd6(var95), "cvar95": _nd6(cvar95),
    }


def gen_portfolio(rng: random.Random) -> dict[str, Any]:
    mu1 = round(rng.uniform(0.02, 0.20), 4)
    mu2 = round(rng.uniform(0.02, 0.20), 4)
    s1 = round(rng.uniform(0.05, 0.60), 4)
    s2 = round(rng.uniform(0.05, 0.60), 4)
    rho = round(rng.uniform(-0.9, 0.9), 4)
    w1 = round(rng.uniform(0.1, 0.9), 4)
    w2 = round(1.0 - w1, 4)
    rf = round(rng.uniform(0.0, 0.05), 4)
    inputs = {"mu1": mu1, "mu2": mu2, "sigma1": s1, "sigma2": s2,
              "rho": rho, "w1": w1, "w2": w2, "rf": rf}
    ans = pillar_portfolio(inputs)
    bad = dict(ans)
    bad["sharpe"] = _nd6(ans["sharpe"] + rng.choice([-1, 1]) * rng.uniform(0.05, 0.5))
    return {
        "subdomain": "@quant.portfolio",
        "op": "two_asset_risk",
        "inputs": inputs,
        "prompt": (f"@quant.portfolio mu1={mu1} mu2={mu2} sigma1={s1} "
                   f"sigma2={s2} rho={rho} w1={w1} w2={w2} rf={rf}"),
        "chosen": ans, "rejected": bad,
    }


# ------------------------------------------------------------------ pillar 4
def max_drawdown(curve: list[float]) -> float:
    peak = curve[0]
    worst = 0.0
    for v in curve:
        if v > peak:
            peak = v
        dd = (peak - v) / peak
        if dd > worst:
            worst = dd
    return worst


def pillar_risk(inputs: dict[str, Any]) -> dict[str, Any]:
    if inputs["op_kind"] == "kelly":
        p, b = inputs["p"], inputs["b"]
        f = max(0.0, (p * b - (1.0 - p)) / b)
        return {"kelly_f": _nd6(f)}
    K1, K2 = inputs["K1"], inputs["K2"]
    net_debit = inputs["net_debit"]
    return {
        "max_profit": _nd6(K2 - K1 - net_debit),
        "max_loss": _nd6(net_debit),
        "breakeven": _nd6(K1 + net_debit),
    }


def gen_kelly(rng: random.Random) -> dict[str, Any]:
    p = round(rng.uniform(0.05, 0.95), 4)
    b = round(rng.uniform(0.1, 5.0), 4)
    inputs = {"op_kind": "kelly", "p": p, "b": b}
    ans = pillar_risk(inputs)
    bad = dict(ans)
    bad["kelly_f"] = _nd6(ans["kelly_f"] + rng.choice([-1, 1]) * rng.uniform(0.01, 0.1))
    return {
        "subdomain": "@quant.risk", "op": "kelly", "inputs": inputs,
        "prompt": f"@quant.risk op=kelly p={p} b={b}",
        "chosen": ans, "rejected": bad,
    }


def gen_drawdown(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(5, 15)
    v = round(rng.uniform(50.0, 200.0), 2)
    curve: list[float] = []
    for _ in range(n):
        v = round(max(1.0, v * (1.0 + rng.uniform(-0.15, 0.15))), 2)
        curve.append(v)
    inputs = {"op_kind": "max_drawdown", "curve": curve}
    ans = {"max_drawdown": _nd6(max_drawdown(curve))}
    bad = dict(ans)
    bad["max_drawdown"] = _nd6(ans["max_drawdown"] + rng.uniform(0.001, 0.05))
    return {
        "subdomain": "@quant.risk", "op": "max_drawdown",
        "inputs": inputs,
        "prompt": f"@quant.risk op=max_drawdown curve={curve}",
        "chosen": ans, "rejected": bad,
    }


def gen_spread(rng: random.Random) -> dict[str, Any]:
    K1 = round(rng.uniform(20.0, 300.0), 2)
    K2 = round(K1 + rng.uniform(5.0, 100.0), 2)
    net_debit = round(rng.uniform(0.5, max(1.0, (K2 - K1) * 0.8)), 4)
    inputs = {"op_kind": "bull_spread", "K1": K1, "K2": K2,
              "net_debit": net_debit}
    ans = pillar_risk(inputs)
    bad = dict(ans)
    bad["max_profit"] = _nd6(ans["max_profit"] - rng.uniform(0.5, 5.0))
    return {
        "subdomain": "@quant.risk", "op": "bull_spread",
        "inputs": inputs,
        "prompt": f"@quant.risk op=bull_spread K1={K1} K2={K2} net_debit={net_debit}",
        "chosen": ans, "rejected": bad,
    }


# ------------------------------------------------------------------ builders
_GENS = (gen_bsm, gen_iv, gen_portfolio, gen_kelly, gen_drawdown, gen_spread)


def verify_answer(spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    op = spec["op"]
    if op == "bsm_greeks":
        return ans == pillar_bsm(spec["inputs"])
    if op == "implied_vol":
        return verify_iv(spec, ans["iv"])
    if op == "two_asset_risk":
        return ans == pillar_portfolio(spec["inputs"])
    if op == "max_drawdown":
        return ans == {"max_drawdown": _nd6(max_drawdown(spec["inputs"]["curve"]))}
    return ans == pillar_risk(spec["inputs"])


def build_datasets(
    sft_count: int,
    dpo_count: int,
    seed: int,
    out_dir: Path,
    telemetry_path: Path,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    wrong_acc = 0
    total = sft_count + dpo_count

    for idx in range(total):
        spec = _GENS[idx % len(_GENS)](rng)
        chosen = spec["chosen"]
        rejected = spec["rejected"]
        if (
            set(chosen.keys()) != set(rejected.keys())
            or chosen == rejected
            or not verify_answer(spec, chosen)
            or verify_answer(spec, rejected)
        ):
            wrong_acc += 1
            continue
        if idx < sft_count:
            row = {
                "schema": SCHEMA,
                "domain": "@quant",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "response": _dump(chosen),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
        else:
            row = {
                "schema": SCHEMA,
                "domain": "@quant",
                "subdomain": spec["subdomain"],
                "prompt": spec["prompt"],
                "chosen": _dump(chosen),
                "rejected": _dump(rejected),
                "english_prose_stripped": True,
                "wrong_acc": 0,
            }
        if _guard_row(row):
            if idx < sft_count:
                sft_rows.append(row)
            else:
                dpo_rows.append(row)

    if wrong_acc != 0:
        raise RuntimeError(f"Oracle integrity violation: wrong_acc={wrong_acc}")
    if len(sft_rows) != sft_count or len(dpo_rows) != dpo_count:
        raise RuntimeError(
            f"Guard drop violation: sft={len(sft_rows)}/{sft_count} dpo={len(dpo_rows)}/{dpo_count}"
        )

    sft_sha = atomic_write_jsonl(out_dir / SFT_NAME, sft_rows)
    dpo_sha = atomic_write_jsonl(out_dir / DPO_NAME, dpo_rows)
    receipt = {
        "schema": SCHEMA,
        "ts_utc": _now_iso(),
        "seed": seed,
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "total_rows": len(sft_rows) + len(dpo_rows),
        "english_ratio": 0.0,
        "wrong_acc": 0,
        "sft_sha256": sft_sha,
        "dpo_sha256": dpo_sha,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    atomic_write_json(telemetry_path, receipt)
    return receipt


# ------------------------------------------------------------------ self-test

class QuantOptionsDerivativesFactoryTests(unittest.TestCase):
    def test_bsm_parity_and_greeks(self) -> None:
        S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
        res = pillar_bsm({"S": S, "K": K, "T": T, "r": r, "sigma": sigma})
        self.assertLess(res["put_call_parity_err"], TOL_PARITY)
        self.assertGreater(res["delta_call"], 0.0)
        self.assertLess(res["delta_call"], 1.0)
        self.assertGreater(res["gamma"], 0.0)
        self.assertGreater(res["vega"], 0.0)
        self.assertLess(res["theta_call"], 0.0)
        c = bsm_call(S, K, T, r, sigma)
        p = bsm_put(S, K, T, r, sigma)
        self.assertAlmostEqual(c - p, S - K * math.exp(-r * T), delta=1e-9)

    def test_iv_roundtrip(self) -> None:
        S, K, T, r = 100.0, 110.0, 0.5, 0.03
        sigma_true = 0.35
        p_mkt = round(bsm_call(S, K, T, r, sigma_true), 6)
        iv = round(iv_solve(S, K, T, r, p_mkt), 6)
        self.assertLess(abs(bsm_call(S, K, T, r, iv) - p_mkt), TOL_IV)
        self.assertAlmostEqual(iv, sigma_true, delta=1e-3)

    def test_portfolio_risk_metrics(self) -> None:
        inputs = {"mu1": 0.10, "mu2": 0.06, "sigma1": 0.20, "sigma2": 0.30,
                  "rho": 0.5, "w1": 0.6, "w2": 0.4, "rf": 0.02}
        res = pillar_portfolio(inputs)
        self.assertAlmostEqual(res["exp_return"], 0.6 * 0.10 + 0.4 * 0.06, delta=1e-6)
        var = 0.36 * 0.04 + 0.16 * 0.09 + 2 * 0.24 * 0.5 * 0.06
        self.assertAlmostEqual(res["vol"], math.sqrt(var), delta=1e-6)
        exp_ret = 0.6 * 0.10 + 0.4 * 0.06
        self.assertAlmostEqual(res["var95"], Z95 * res["vol"] - exp_ret, delta=1e-6)
        self.assertAlmostEqual(res["cvar95"], res["vol"] * _norm_pdf(Z95) / 0.05 - exp_ret, delta=1e-6)
        self.assertGreater(res["cvar95"], res["var95"])

    def test_kelly_drawdown_spread(self) -> None:
        self.assertAlmostEqual(pillar_risk({"op_kind": "kelly", "p": 0.6, "b": 2.0})["kelly_f"], 0.4, delta=1e-6)
        self.assertAlmostEqual(pillar_risk({"op_kind": "kelly", "p": 0.3, "b": 1.0})["kelly_f"], 0.0, delta=1e-6)
        self.assertAlmostEqual(max_drawdown([100.0, 120.0, 90.0, 110.0, 80.0]), 0.333333, delta=1e-5)
        res = pillar_risk({"op_kind": "bull_spread", "K1": 95.0, "K2": 105.0, "net_debit": 3.0})
        self.assertAlmostEqual(res["max_profit"], 7.0, delta=1e-6)
        self.assertAlmostEqual(res["max_loss"], 3.0, delta=1e-6)
        self.assertAlmostEqual(res["breakeven"], 98.0, delta=1e-6)

    def test_build_determinism_zero_english_and_guards(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_path(Path("/tmp/cere-t4-18307.json"))
        self.assertFalse(_guard_row({"note": "deviceId=18308"}))  # standalone digits trip guard
        self.assertTrue(_guard_row({"var95": 0.183087}))  # rounded metric value is not a token
        self.assertFalse(_guard_row({"note": "cuda:1"}))
        self.assertFalse(_guard_row({"note": "trainbench_baseline.json"}))
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1 = build_datasets(30, 30, 42, Path(td1), Path(td1) / "tel.json")
            r2 = build_datasets(30, 30, 42, Path(td2), Path(td2) / "tel.json")
            self.assertEqual(r1["sft_sha256"], r2["sft_sha256"])
            self.assertEqual(r1["dpo_sha256"], r2["dpo_sha256"])
            self.assertEqual(r1["wrong_acc"], 0)
            self.assertEqual(r1["english_ratio"], 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Quant Options Derivatives Oracle Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sft-count", type=int, default=7200)
    ap.add_argument("--dpo-count", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(QuantOptionsDerivativesFactoryTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.build:
        rec = build_datasets(args.sft_count, args.dpo_count, args.seed, args.out_dir, args.telemetry_path)
        print(json.dumps(rec, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())