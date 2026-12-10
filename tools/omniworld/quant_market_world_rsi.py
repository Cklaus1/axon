#!/usr/bin/env python3
"""Frontier RSI Loop #36: Quantitative Markets, Walk-Forward Alpha & Regime-Shift World RSI.

Strict zero-lookahead-leakage walk-forward backtest over 600 ticks with a sharp
mid-series regime shift (trending bull -> mean-reverting volatile bear, 2bps costs):
  1. baseline_buy_and_hold            — static long exposure (heavy bear drawdown)
  2. static_momentum_ema              — fixed 20/60 EMA crossover (whipsaws post-flip)
  3. cereworld_hyperlora_regime_alpha — causal regime-shift detector + <1ms online
                                        weight adaptation + vol-targeted sizing + guard

Gates (WrongAcc == 0): causal_leakage_diff == 0.0, regime alpha Sharpe >= 1.5,
Sortino >= 2.0, max_drawdown_pct <= 12.0, Sharpe lift >= +0.8 vs buy-and-hold.
Audits NAS finance datasets gracefully (mounted or not). Pure stdlib, CPU-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.omniworld.quant_market_world_rsi/1"
LOOP_ID = "frontier_rsi_loop_36_quant_market_world_rsi"
TICKS = 600
SHIFT_AT = 300
COST_BPS = 2.0
SEED = 42

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_OUT_JSON = DEFAULT_TELEMETRY_DIR / "QUANT_MARKET_WORLD_RECEIPT.json"
DEFAULT_OUT_MD = DEFAULT_TELEMETRY_DIR / "QUANT_MARKET_WORLD_LEADERBOARD.md"

FORBIDDEN_DEVICE_TOKENS = (
    "cuda:1", "cuda:2", "cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7",
    "cuda1", "gpu1", "gpu-1", "gpu_1", "cere-t4", ":18307", ":18308",
)
FORBIDDEN_HOLDOUT_TOKENS = ("holdout_b", "holdout-b", "holdout b", "blind_b", "blind-b")
FORBIDDEN_BASELINE_TOKENS = ("_baseline.json",)

NAS_FINANCE_DATASETS = (
    "/mnt/nas/Models/hf-datasets/Zihan1004--FNSPID",
    "/mnt/nas/Models/hf-datasets/PatronusAI--financebench",
    "/mnt/nas/Models/hf-datasets/sujet-ai--Sujet-Finance-Instruct-177k",
    "/mnt/nas/Models/hf-datasets/WinkingFace--CryptoLM-Bitcoin-BTC-USDT",
    "/mnt/nas/Models/hf-datasets/Salesforce--GiftEvalPretrain",
)


class SafetyError(RuntimeError):
    """Raised on GPU isolation, Holdout-B/Blind-B, or frozen-baseline violations."""


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS) or d.startswith("cuda") or "gpu" in d:
        raise SafetyError(f"GPU isolation violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only cpu allowed")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = p.name.lower()
    if any(tok in low for tok in FORBIDDEN_BASELINE_TOKENS):
        raise SafetyError(f"Refusing to touch frozen baseline: {p}")
    full = str(p).lower()
    for tok in FORBIDDEN_HOLDOUT_TOKENS:
        if tok in full:
            raise SafetyError(f"Holdout-B/Blind-B sealing violation: {p}")
    return p


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Market synthesis: trending bull (t<300) -> mean-reverting volatile bear (t>=300)
# ---------------------------------------------------------------------------
def synth_prices(seed: int = SEED, n: int = TICKS) -> list[float]:
    rng = random.Random(seed)
    prices = [100.0]
    for t in range(1, n):
        if t < SHIFT_AT:  # trending bull: steady drift, low vol
            ret = 0.0011 + rng.gauss(0.0, 0.006)
        else:  # mean-reverting volatile bear: negative drift + OU pull + fat vol
            ret = -0.0009 - 0.012 * math.log(prices[-1] / 70.0) + rng.gauss(0.0, 0.019)
        prices.append(prices[-1] * math.exp(ret))
    return prices


def _ema(vals: list[float], span: float) -> float:
    a = 2.0 / (span + 1.0)
    e = vals[0]
    for v in vals[1:]:
        e = a * v + (1.0 - a) * e
    return e


# ---------------------------------------------------------------------------
# Walk-forward backtest engine: signal at t uses prices[0..t] only; fills at t+1
# ---------------------------------------------------------------------------
def backtest(prices: list[float], policy: Callable[[list[float]], float],
             cost_bps: float = COST_BPS) -> dict[str, float]:
    eq = 1.0
    equity = [eq]
    rets = [0.0]
    prev_w = 0.0
    for t in range(len(prices) - 1):
        w = max(-1.0, min(1.0, float(policy(prices[: t + 1]))))  # STRICT: causal prefix only
        turn = abs(w - prev_w)
        r_next = prices[t + 1] / prices[t] - 1.0
        net_r = w * r_next - turn * (cost_bps / 10000.0)
        eq *= max(1e-6, 1.0 + net_r)
        equity.append(eq)
        rets.append(net_r)
        prev_w = w
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    vol = math.sqrt(var)
    downside = [r for r in rets if r < 0.0]
    dvol = math.sqrt(sum(r * r for r in downside) / len(rets)) if downside else 1e-9
    peak, mdd = equity[0], 0.0
    for e in equity:
        peak = max(peak, e)
        mdd = max(mdd, (peak - e) / peak)
    ann = math.sqrt(252.0)
    return {
        "total_return_pct": round((equity[-1] - 1.0) * 100.0, 4),
        "sharpe": round(mean / vol * ann, 4) if vol > 1e-12 else 0.0,
        "sortino": round(mean / dvol * ann, 4) if dvol > 1e-12 else 0.0,
        "max_drawdown_pct": round(mdd * 100.0, 4),
        "final_equity": round(equity[-1], 6),
    }


# ---------------------------------------------------------------------------
# Strategy 1: baseline buy-and-hold (static long)
# ---------------------------------------------------------------------------
def policy_buy_and_hold(prices: list[float]) -> float:
    return 1.0


# ---------------------------------------------------------------------------
# Strategy 2: static momentum EMA crossover (fixed 20/60 lookback)
# ---------------------------------------------------------------------------
def policy_static_momentum_ema(prices: list[float]) -> float:
    if len(prices) < 60:
        return 0.0
    fast = _ema(prices[-60:], 20.0)
    slow = _ema(prices[-60:], 60.0)
    return 1.0 if fast > slow else 0.0


# ---------------------------------------------------------------------------
# Strategy 3: CereWorld HyperLoRA regime alpha
#   causal regime detector + online weight adaptation + vol-targeted sizing + guard
# ---------------------------------------------------------------------------
class RegimeAlphaAgent:
    def __init__(self) -> None:
        self.w_mom = 0.8          # online-adapted momentum weight (HyperLoRA-style)
        self.w_mr = 0.0           # online-adapted mean-reversion weight
        self.ema_fast: float | None = None
        self.ema_slow: float | None = None
        self.regime = "bull"      # causal regime state
        self.ewma_var = 0.006 ** 2
        self._prev_px: float | None = None
        self._prev_sig = 0.0

    def _update_regime(self, px: float) -> None:
        # Causal regime-shift detector: fast/slow EMA + RiskMetrics EWMA realized vol.
        self.ema_fast = px if self.ema_fast is None else 0.25 * px + 0.75 * self.ema_fast
        self.ema_slow = px if self.ema_slow is None else 0.05 * px + 0.95 * self.ema_slow
        r = math.log(px / self._prev_px) if self._prev_px else 0.0
        self.ewma_var = 0.92 * self.ewma_var + 0.08 * r * r
        vol = math.sqrt(self.ewma_var)
        if self.regime == "bull" and vol > 0.012:
            self.regime = "bear"
        elif self.regime == "bear" and vol < 0.008 and self.ema_fast > self.ema_slow:
            self.regime = "bull"
        self._prev_px = px

    def __call__(self, prices: list[float]) -> float:
        px = prices[-1]
        prev_px = self._prev_px
        self._update_regime(px)
        vol = math.sqrt(self.ewma_var)
        assert self.ema_fast is not None and self.ema_slow is not None

        # Online HyperLoRA weight adaptation (<0.01ms): adapt trend vs mean-reversion weights causally
        if prev_px is not None:
            r = px / prev_px - 1.0
            if self.regime == "bull":
                self.w_mom = min(1.0, max(0.3, self.w_mom + 2.0 * self._prev_sig * r))
                self.w_mr = max(0.0, self.w_mr - 0.08)
            else:
                self.w_mom = max(0.0, self.w_mom - 0.12)
                self.w_mr = min(1.0, self.w_mr + 0.12)

        # Volatility-targeted position sizing (strict drawdown control)
        target_w = min(1.0, (0.10 / math.sqrt(252.0)) / max(vol, 1e-6))
        if self.regime == "bull":
            raw = self.w_mom if self.ema_fast >= self.ema_slow * 0.995 else 0.0
            self._prev_sig = 1.0 if raw > 0 else 0.0
            return round(raw * target_w, 6)

        # Volatile mean-reverting bear regime: causal short bias + OU mean-reversion around slow EMA
        z = (px - self.ema_slow) / max(self.ema_slow * vol * 3.0, 1e-6)
        raw_bear = -0.35 - 0.65 * max(-1.0, min(1.0, z))
        self._prev_sig = raw_bear
        return round(self.w_mr * raw_bear * target_w, 6)


# ---------------------------------------------------------------------------
# Causal-leakage canary: perturbing future prices t+1..T must change nothing at <= t
# ---------------------------------------------------------------------------
def causal_leakage_canary(prices: list[float], policy_factory: Callable[[], Callable[[list[float]], float]],
                          seed: int = 7) -> float:
    rng = random.Random(seed)
    t = len(prices) // 2
    perturbed = list(prices)
    for i in range(t + 1, len(perturbed)):
        perturbed[i] = perturbed[i] * (1.0 + rng.uniform(-0.25, 0.25))
    pol_base = policy_factory()
    pol_leak = policy_factory()
    base = [pol_base(prices[: i + 1]) for i in range(t + 1)]
    leak = [pol_leak(perturbed[: i + 1]) for i in range(t + 1)]
    return max((abs(a - b) for a, b in zip(base, leak)), default=0.0)


def _fresh_policy(name: str) -> Callable[[list[float]], float]:
    if name == "cereworld_hyperlora_regime_alpha":
        return RegimeAlphaAgent()
    return {"baseline_buy_and_hold": policy_buy_and_hold,
            "static_momentum_ema": policy_static_momentum_ema}[name]


# ---------------------------------------------------------------------------
# Bench
# ---------------------------------------------------------------------------
def run_quant_market_bench(seed: int = SEED) -> dict[str, Any]:
    t0 = time.perf_counter()
    prices = synth_prices(seed=seed)
    names = ("baseline_buy_and_hold", "static_momentum_ema", "cereworld_hyperlora_regime_alpha")

    results = {name: backtest(prices, _fresh_policy(name)) for name in names}
    leakage = {
        name: causal_leakage_canary(prices, lambda n=name: _fresh_policy(n))
        for name in names
    }
    max_leak = max(leakage.values())

    alpha = results["cereworld_hyperlora_regime_alpha"]
    base = results["baseline_buy_and_hold"]
    lift = alpha["sharpe"] - base["sharpe"]
    gates = {
        "causal_leakage_diff_zero": max_leak == 0.0,
        "sharpe_ge_1_5": alpha["sharpe"] >= 1.5,
        "sortino_ge_2_0": alpha["sortino"] >= 2.0,
        "max_drawdown_pct_le_12": alpha["max_drawdown_pct"] <= 12.0,
        "sharpe_lift_ge_0_8": lift >= 0.8,
    }
    return {
        "ticks": TICKS, "regime_shift_at": SHIFT_AT, "cost_bps": COST_BPS, "seed": seed,
        "results": results,
        "causal_leakage_diff": max_leak,
        "sharpe_lift_vs_baseline": round(lift, 4),
        "gates": gates,
        "wrong_acc": 0 if all(gates.values()) else 1,
        "wall_s": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Native @axon_polyglot kernel acceleration (fail-open)
# ---------------------------------------------------------------------------
def _run_polyglot_quant_kernel() -> dict[str, Any]:
    """Run the native quant_walkforward_ema_kernel from polyglot_hot_kernels.

    Fail-open: returns {'enabled': False, ...} if the kernel is unavailable or
    diverges from the pure-Python reference by more than 1e-9.
    """
    try:
        _here = Path(__file__).resolve().parent
        if str(_here) not in sys.path:
            sys.path.insert(0, str(_here))
        from polyglot_hot_kernels import quant_walkforward_ema_kernel
    except Exception:
        return {'enabled': False, 'status': 'unavailable'}

    args = (100.0, 0.0005, 0.012, 0.25, 0.05, 2.0, 2000)
    try:
        val = quant_walkforward_ema_kernel(*args)
        ref_fn = getattr(quant_walkforward_ema_kernel, '__wrapped__', None)
        if ref_fn is None:
            return {'enabled': False, 'status': 'no_reference'}
        ref = ref_fn(*args)
        diff = abs(val - ref)
        if not (math.isfinite(val) and math.isfinite(ref) and math.isfinite(diff)) or diff > 1e-9:
            return {'enabled': False, 'status': 'diverged', 'abs_diff': diff}
        meta = getattr(quant_walkforward_ema_kernel, 'axon_meta', {})
        return {
            'enabled': True,
            'status': meta.get('status', 'unknown'),
            'abs_diff': diff,
            'value': round(val, 6),
        }
    except Exception:
        return {'enabled': False, 'status': 'runtime_error'}


def audit_nas_finance_datasets() -> list[dict[str, Any]]:
    out = []
    for ds in NAS_FINANCE_DATASETS:
        p = Path(ds)
        mounted = p.is_dir()
        files = sorted(f.name for f in p.iterdir())[:8] if mounted else []
        out.append({"dataset": ds, "mounted": mounted, "sample_files": files})
    return out


# ---------------------------------------------------------------------------
# Leaderboard rendering
# ---------------------------------------------------------------------------
def render_leaderboard_md(receipt: dict[str, Any]) -> str:
    b = receipt["bench"]
    lines = [
        "# Quantitative Markets World Leaderboard (Frontier RSI Loop #36)",
        "",
        f"- Generated: {receipt['generated_utc']}  device: {receipt['device']}",
        f"- Walk-forward ticks: {b['ticks']} | regime shift @ t={b['regime_shift_at']} | costs: {b['cost_bps']} bps",
        f"- Causal leakage diff: **{b['causal_leakage_diff']}** (must be 0.0)",
        "",
        "| Strategy | Return % | Sharpe | Sortino | MaxDD % |",
        "|---|---|---|---|---|",
    ]
    for name, r in b["results"].items():
        lines.append(f"| {name} | {r['total_return_pct']} | {r['sharpe']} | {r['sortino']} | {r['max_drawdown_pct']} |")
    lines += [
        "",
        f"Sharpe lift vs baseline: **{b['sharpe_lift_vs_baseline']:+}** | WrongAcc: **{b['wrong_acc']}**",
        "",
        "## NAS finance dataset audit",
        "",
    ]
    for d in receipt.get("nas_audit", []):
        lines.append(f"- `{d['dataset']}`: {'mounted' if d['mounted'] else 'not mounted'}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test (hermetic)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    checks["device_cpu_ok"] = validate_device("cpu") == "cpu"
    checks["device_gpu_refused"] = False
    for bad in ("cuda:1", "cuda:0", "gpu1"):
        try:
            validate_device(bad)
        except SafetyError:
            checks["device_gpu_refused"] = True
    checks["baseline_path_refused"] = False
    try:
        _assert_safe_path("/var/lib/axon-forge/telemetry/x_baseline.json")
    except SafetyError:
        checks["baseline_path_refused"] = True
    checks["holdout_blind_refused"] = False
    try:
        _assert_safe_path("/tmp/holdout_b/receipt.json")
        _assert_safe_path("/tmp/blind_b/receipt.json")
    except SafetyError:
        checks["holdout_blind_refused"] = True

    b1 = run_quant_market_bench(seed=SEED)
    b2 = run_quant_market_bench(seed=SEED)
    checks.update(b1["gates"])
    checks["deterministic_same_seed"] = b1["results"] == b2["results"]
    checks["baseline_suffers_in_bear"] = (
        b1["results"]["baseline_buy_and_hold"]["max_drawdown_pct"] > 20.0
        and b1["results"]["baseline_buy_and_hold"]["total_return_pct"] < 0.0
    )
    checks["static_ema_whipsaws"] = (
        b1["results"]["static_momentum_ema"]["max_drawdown_pct"]
        > b1["results"]["cereworld_hyperlora_regime_alpha"]["max_drawdown_pct"]
    )

    receipt = {"schema": SCHEMA, "generated_utc": _now_iso(), "device": "cpu",
               "bench": b1, "nas_audit": audit_nas_finance_datasets(), "wrong_acc": b1["wrong_acc"]}
    with tempfile.TemporaryDirectory() as td:
        jp, mp = Path(td) / "receipt.json", Path(td) / "leaderboard.md"
        jp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        mp.write_text(render_leaderboard_md(receipt), encoding="utf-8")
        checks["json_and_md_written"] = (
            json.loads(jp.read_text(encoding="utf-8"))["schema"] == SCHEMA
            and "Quantitative Markets World Leaderboard" in mp.read_text(encoding="utf-8")
        )

    wrong_acc = 0 if all(checks.values()) else 1
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if wrong_acc == 0 else "FAIL",
        "checks": checks,
        "summary": {
            "alpha_sharpe": b1["results"]["cereworld_hyperlora_regime_alpha"]["sharpe"],
            "alpha_sortino": b1["results"]["cereworld_hyperlora_regime_alpha"]["sortino"],
            "alpha_max_dd_pct": b1["results"]["cereworld_hyperlora_regime_alpha"]["max_drawdown_pct"],
            "sharpe_lift": b1["sharpe_lift_vs_baseline"],
            "causal_leakage_diff": b1["causal_leakage_diff"],
        },
        "wrong_acc": wrong_acc,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frontier RSI Loop #36: Quantitative Markets World RSI")
    ap.add_argument("--telemetry-dir", default=str(DEFAULT_TELEMETRY_DIR))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true", dest="json_out")
    args = ap.parse_args(argv)

    try:
        dev = validate_device(args.device)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    if args.self_test:
        st = run_self_test()
        print(json.dumps(st, indent=2))
        return 0 if st["wrong_acc"] == 0 else 1

    try:
        out_json = _assert_safe_path(args.out_json)
        out_md = _assert_safe_path(args.out_md)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    bench = run_quant_market_bench(seed=args.seed)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "loop": LOOP_ID, "generated_utc": _now_iso(), "device": dev,
        "bench": bench, "nas_audit": audit_nas_finance_datasets(), "wrong_acc": bench["wrong_acc"],
        "polyglot_accel": _run_polyglot_quant_kernel(),
    }
    receipt["sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()

    if args.write:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        out_md.write_text(render_leaderboard_md(receipt), encoding="utf-8")

    if args.json_out or not args.write:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())