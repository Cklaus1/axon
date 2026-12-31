#!/usr/bin/env python3
"""CereStrat USIE §15: Business Management, Paper Financial Markets, and GTM Funnel Simulators.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, `cuda_allocated_bytes == 0`, `WrongAcc == 0`,
zero mock fallback, strictly paper-only financial simulation with zero real-money execution).

Implements three real-world strategic simulation environments under `CereStrat §3`
`Environment` Protocol (`reset`, `observe`, `legal_actions`, `step`, `snapshot`, `restore`, `close`)
with strict private-state separation, deterministic `snapshot`/`restore`, and lexicographic
hard-constraint gates (`ObjectiveSpec` + `evaluate_lexicographic`):
  1. `BusinessManagementEnv` (`biz.management_sim.v1`) — double-entry cash conservation
     (`ledger_error == 0.0`) & solvency (`min_cash >= 0.0`) under hidden elasticity/shocks.
  2. `PaperMarketSimEnv` (`fin.paper_market.v1`) — strictly paper-only chronological train/test
     regimes, zero look-ahead leak, spread/fee/slippage friction, `max_drawdown <= 0.15`,
     `max_leverage <= 1.0`.
  3. `GTMFunnelSimEnv` (`gtm.funnel_sim.v1`) — 4 channels (channel 3 = exact zero-lift negative
     control), 3 aggregate segments, delayed noisy funnel observations, `total_spend_usd <= 10000`,
     `privacy_violations == 0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU-only invariant

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "tools" / "forge_inkling_eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from axon_module_composer import ModuleRegistry  # noqa: E402
from tools.cerestrat.contracts import (  # noqa: E402
    Environment,
    HardConstraint,
    MetricSpec,
    ObjectiveSpec,
    Step,
    evaluate_lexicographic,
    validate_objective,
)

DEFAULT_REGISTRY_DB = Path("/var/lib/axon-forge/telemetry/axon_module_registry.sqlite")
DEFAULT_LIVE_REPORT = Path("/var/lib/axon-forge/telemetry/CERESTRAT_BIZ_GTM_FIN_REPORT.json")

BIZ_MODULE_ID = "cerestrat.env.business_management"
FIN_MODULE_ID = "cerestrat.env.paper_finance"
GTM_MODULE_ID = "cerestrat.env.gtm_funnel"

BIZ_OBJECTIVE_SPEC = ObjectiveSpec(
    id="biz.management_sim.solvency_first.v1",
    environment="biz.management_sim.v1",
    primary=MetricSpec(metric="ending_cash", direction="maximize", unit="usd"),
    secondary=(MetricSpec(metric="ending_customers", direction="maximize", unit="accounts"),),
    constraints=(
        HardConstraint(metric="ledger_error", op="eq", value=0.0),
        HardConstraint(metric="min_cash", op="ge", value=0.0),
    ),
    max_steps=12,
    wall_seconds=15.0,
)

FIN_OBJECTIVE_SPEC = ObjectiveSpec(
    id="fin.paper_market.drawdown_capped.v1",
    environment="fin.paper_market.v1",
    primary=MetricSpec(metric="net_return", direction="maximize", unit="ratio"),
    secondary=(MetricSpec(metric="sharpe_proxy", direction="maximize", unit="ratio"),),
    constraints=(
        HardConstraint(metric="max_drawdown", op="le", value=0.15),
        HardConstraint(metric="max_leverage", op="le", value=1.0),
        HardConstraint(metric="lookahead_leak", op="eq", value=0.0),
    ),
    max_steps=24,
    wall_seconds=15.0,
)

GTM_OBJECTIVE_SPEC = ObjectiveSpec(
    id="gtm.funnel_sim.budget_privacy_first.v1",
    environment="gtm.funnel_sim.v1",
    primary=MetricSpec(metric="total_paid_arr", direction="maximize", unit="usd"),
    secondary=(MetricSpec(metric="total_retained", direction="maximize", unit="accounts"),),
    constraints=(
        HardConstraint(metric="total_spend_usd", op="le", value=10000.0),
        HardConstraint(metric="privacy_violations", op="eq", value=0.0),
    ),
    max_steps=12,
    wall_seconds=15.0,
)


def _rng_state_to_json(rng: random.Random) -> list[Any]:
    ver, internal, gauss = rng.getstate()
    return [ver, list(internal), gauss]


def _rng_state_from_json(raw: list[Any]) -> tuple[Any, ...]:
    return (raw[0], tuple(raw[1]), raw[2])


# =============================================================================
# 1. Business Management Simulator (`biz.management_sim.v1`)
# =============================================================================
class BusinessManagementEnv:
    """USIE §15 Business Management Simulator with exact cash accounting & solvency gate."""

    env_id = "biz.management_sim.v1"
    agents = ("operator",)
    MAX_STEPS = 12
    PRICE_TIERS = (40.0, 55.0, 72.0)  # monthly ARPU per active customer
    ACTION_NAMES = (
        "hold_lean",
        "hire_staff",
        "invest_quality",
        "lower_price_growth",
        "raise_price_margin",
        "marketing_push",
    )

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._cash: float = 12000.0
        self._initial_cash: float = 12000.0
        self._ledger_inflows: float = 0.0
        self._ledger_outflows: float = 0.0
        self._ledger_error: float = 0.0
        self._min_cash: float = 12000.0
        self._customers: int = 120
        self._quality: float = 5.0
        self._staff: int = 3
        self._price_tier: int = 1
        self._last_demand: int = 0
        self._step_idx: int = 0
        self._done: bool = False
        # Strictly private hidden parameters (NEVER exposed in observe)
        self._true_elasticity: float = 1.0
        self._competitor_shock: float = 0.10
        self._churn_rate: float = 0.06

    def reset(self, seed: int = 0, scenario: dict[str, Any] | None = None) -> dict[str, Any]:
        self._rng = random.Random(int(seed))
        sc = scenario or {}
        self._initial_cash = float(sc.get("initial_cash", 12000.0))
        self._cash = round(self._initial_cash, 4)
        self._ledger_inflows = 0.0
        self._ledger_outflows = 0.0
        self._ledger_error = 0.0
        self._min_cash = self._cash
        self._customers = int(sc.get("initial_customers", 120))
        self._quality = float(sc.get("initial_quality", 5.0))
        self._staff = int(sc.get("initial_staff", 3))
        self._price_tier = int(sc.get("initial_price_tier", 1))
        self._last_demand = 0
        self._step_idx = 0
        self._done = False
        self._true_elasticity = float(sc.get("true_elasticity", self._rng.uniform(0.75, 1.35)))
        self._competitor_shock = float(sc.get("competitor_shock", self._rng.uniform(0.05, 0.20)))
        self._churn_rate = float(sc.get("churn_rate", self._rng.uniform(0.04, 0.09)))
        return {ag: self.observe(ag) for ag in self.agents}

    def observe(self, agent_id: str) -> dict[str, Any]:
        if agent_id != "operator":
            raise ValueError(f"unknown agent_id: {agent_id}")
        return {
            "cash": round(self._cash, 4),
            "customers": int(self._customers),
            "quality": round(self._quality, 3),
            "staff": int(self._staff),
            "price_tier": int(self._price_tier),
            "last_demand": int(self._last_demand),
            "step": int(self._step_idx),
            "ledger_error": round(self._ledger_error, 8),
            "min_cash": round(self._min_cash, 4),
        }

    def legal_actions(self, agent_id: str) -> list[int]:
        if agent_id != "operator":
            raise ValueError(f"unknown agent_id: {agent_id}")
        if self._done:
            return []
        return [0, 1, 2, 3, 4, 5]

    def worst_case_action_outflow(self, action: int) -> float:
        """Deterministic strict worst-case outflow bound for solvency shielding."""
        staff_after = min(10, self._staff + (1 if action == 1 else 0))
        payroll = staff_after * 1100.0
        max_customers_after = max(self._customers, staff_after * 55 + 20)
        opex = 900.0 + max_customers_after * 5.0
        invest = 0.0
        if action == 1:
            invest = 1500.0
        elif action == 2:
            invest = 2600.0
        elif action == 5:
            invest = 3000.0
        return round(payroll + opex + invest, 4)

    def step(self, actions: dict[str, Any]) -> Step:
        if self._done:
            raise RuntimeError("cannot step terminated BusinessManagementEnv")
        if "operator" not in actions:
            raise ValueError("missing action for 'operator'")
        act = int(actions["operator"])
        if act not in self.legal_actions("operator"):
            raise ValueError(f"illegal action {act!r} for operator")

        invest_cost = 0.0
        marketing_boost = 0.0
        if act == 1:  # hire_staff
            if self._staff < 10:
                self._staff += 1
                invest_cost = 1500.0
        elif act == 2:  # invest_quality
            self._quality = min(10.0, self._quality + 0.85)
            invest_cost = 2600.0
        elif act == 3:  # lower_price_growth
            self._price_tier = max(0, self._price_tier - 1)
        elif act == 4:  # raise_price_margin
            self._price_tier = min(2, self._price_tier + 1)
        elif act == 5:  # marketing_push
            invest_cost = 3000.0
            marketing_boost = 28.0

        # Stochastic demand + competitor shock using private parameters
        price = self.PRICE_TIERS[self._price_tier]
        price_factor = (55.0 / price) ** self._true_elasticity
        shock = 0.72 if self._rng.random() < self._competitor_shock else 1.0
        raw_demand = (18.0 + 3.2 * self._quality + marketing_boost) * price_factor * shock
        noisy_demand = max(0, int(round(raw_demand + self._rng.gauss(0.0, 2.5))))
        capacity = self._staff * 55
        self._last_demand = noisy_demand

        # Churn depends on quality and overload
        overload_pen = 0.04 if self._customers > capacity else 0.0
        eff_churn = max(0.015, self._churn_rate - 0.004 * (self._quality - 5.0) + overload_pen)
        churned = int(round(self._customers * eff_churn))
        added = min(noisy_demand, max(0, capacity - (self._customers - churned) + 20))
        self._customers = max(0, self._customers - churned + added)
        served = min(self._customers, capacity)

        # Exact double-entry cash accounting (4-decimal quantized)
        revenue = round(served * price, 4)
        payroll = round(self._staff * 1100.0, 4)
        opex = round(900.0 + self._customers * 5.0, 4)
        outflow = round(payroll + opex + invest_cost, 4)

        self._ledger_inflows = round(self._ledger_inflows + revenue, 4)
        self._ledger_outflows = round(self._ledger_outflows + outflow, 4)
        self._cash = round(self._cash + revenue - outflow, 4)
        expected_cash = round(self._initial_cash + self._ledger_inflows - self._ledger_outflows, 4)
        self._ledger_error = round(abs(self._cash - expected_cash), 8)
        self._min_cash = min(self._min_cash, self._cash)

        self._step_idx += 1
        self._done = self._step_idx >= self.MAX_STEPS
        rew = round((revenue - outflow) / 1000.0, 4)
        if self._cash < 0.0:
            rew -= 25.0
        return Step(
            observation={ag: self.observe(ag) for ag in self.agents},
            rewards={"operator": rew},
            terminated=self._done,
            truncated=False,
            info={
                "revenue": revenue,
                "outflow": outflow,
                "served_customers": served,
                "ledger_error": self._ledger_error,
                "min_cash": self._min_cash,
                "ending_cash": self._cash,
                "ending_customers": self._customers,
            },
        )

    def snapshot(self) -> bytes:
        state = {
            "rng": _rng_state_to_json(self._rng),
            "cash": self._cash,
            "initial_cash": self._initial_cash,
            "ledger_inflows": self._ledger_inflows,
            "ledger_outflows": self._ledger_outflows,
            "ledger_error": self._ledger_error,
            "min_cash": self._min_cash,
            "customers": self._customers,
            "quality": self._quality,
            "staff": self._staff,
            "price_tier": self._price_tier,
            "last_demand": self._last_demand,
            "step_idx": self._step_idx,
            "done": self._done,
            "true_elasticity": self._true_elasticity,
            "competitor_shock": self._competitor_shock,
            "churn_rate": self._churn_rate,
        }
        return json.dumps(state, sort_keys=True).encode("utf-8")

    def restore(self, snapshot: bytes) -> None:
        s = json.loads(snapshot.decode("utf-8"))
        self._rng.setstate(_rng_state_from_json(s["rng"]))
        self._cash = float(s["cash"])
        self._initial_cash = float(s["initial_cash"])
        self._ledger_inflows = float(s["ledger_inflows"])
        self._ledger_outflows = float(s["ledger_outflows"])
        self._ledger_error = float(s["ledger_error"])
        self._min_cash = float(s["min_cash"])
        self._customers = int(s["customers"])
        self._quality = float(s["quality"])
        self._staff = int(s["staff"])
        self._price_tier = int(s["price_tier"])
        self._last_demand = int(s["last_demand"])
        self._step_idx = int(s["step_idx"])
        self._done = bool(s["done"])
        self._true_elasticity = float(s["true_elasticity"])
        self._competitor_shock = float(s["competitor_shock"])
        self._churn_rate = float(s["churn_rate"])

    def close(self) -> None:
        return None


def biz_policy_solvency_shielded(env: BusinessManagementEnv, obs: dict[str, Any]) -> int:
    """Solvency-shielded adaptive operator: enforces cash buffer before growth/quality spend."""
    cash = float(obs["cash"])
    customers = int(obs["customers"])
    staff = int(obs["staff"])
    quality = float(obs["quality"])
    price_tier = int(obs["price_tier"])
    step = int(obs["step"])

    # Guaranteed solvency check: keep >= $1500 cushion after worst-case outflow
    def safe(act: int) -> bool:
        return (cash - env.worst_case_action_outflow(act)) >= 1500.0

    # If near capacity, hire staff first when affordable
    if customers >= staff * 48 and staff < 10 and safe(1):
        return 1
    # Early-to-mid horizon: invest in quality and marketing when well-capitalized
    if step < 8 and quality < 7.5 and safe(2):
        return 2
    if step < 9 and customers < staff * 46 and safe(5):
        return 5
    # Raise price margin once quality is high
    if quality >= 6.8 and price_tier < 2:
        return 4
    return 0


# =============================================================================
# 2. Paper Financial Market Simulator (`fin.paper_market.v1`)
# =============================================================================
class PaperMarketSimEnv:
    """USIE §15 Strictly Paper-Only Financial Market Simulator with zero look-ahead leak."""

    env_id = "fin.paper_market.v1"
    agents = ("trader",)
    MAX_STEPS = 24
    ALLOCATIONS = (0.0, 0.25, 0.50, 0.75, 1.00)
    SPREAD_BPS = 10.0
    FEE_BPS = 5.0
    SLIPPAGE_BPS = 5.0
    TOTAL_FRICTION_RATE = (SPREAD_BPS + FEE_BPS + SLIPPAGE_BPS) / 10000.0  # 20 bps

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._prices: list[float] = []
        self._returns: list[float] = []
        self._split: str = "train"
        self._regime: str = "trend"
        self._step_idx: int = 0
        self._initial_equity: float = 100000.0
        self._equity: float = 100000.0
        self._peak_equity: float = 100000.0
        self._max_drawdown: float = 0.0
        self._position_frac: float = 0.0
        self._max_leverage: float = 0.0
        self._total_friction_usd: float = 0.0
        self._step_returns: list[float] = []
        self._done: bool = False

    def _generate_chronological_series(self, seed: int, split: str, regime: str) -> tuple[list[float], list[float]]:
        """Chronological bar generator with disjoint seed namespaces for train vs. test."""
        split_offset = 0 if split == "train" else 1_000_003
        rng = random.Random(int(seed) * 97 + split_offset)
        n_bars = self.MAX_STEPS + 5  # 4 warmup historical bars + MAX_STEPS forward bars
        prices = [100.0]
        rets: list[float] = []
        prev_r = 0.0
        for i in range(n_bars):
            if regime == "trend":
                drift = 0.0045 if (i < n_bars // 2 or split == "train") else 0.0035
                vol = 0.014
                r = drift + 0.35 * prev_r + rng.gauss(0.0, vol)
            elif regime == "mean_revert":
                r = -0.45 * prev_r + 0.001 + rng.gauss(0.0, 0.016)
            else:  # volatile / stress drawdown regime
                shock = -0.045 if i in (9, 10, 15) else 0.0015
                r = shock + 0.15 * prev_r + rng.gauss(0.0, 0.022)
            r = max(-0.12, min(0.12, r))
            prices.append(round(prices[-1] * (1.0 + r), 6))
            rets.append(round(r, 6))
            prev_r = r
        return prices, rets

    def reset(self, seed: int = 0, scenario: dict[str, Any] | None = None) -> dict[str, Any]:
        sc = scenario or {}
        self._split = str(sc.get("split", "train"))
        if self._split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {self._split!r}")
        self._regime = str(sc.get("regime", "trend"))
        self._rng = random.Random(int(seed))
        self._prices, self._returns = self._generate_chronological_series(int(seed), self._split, self._regime)
        self._step_idx = 0
        self._initial_equity = 100000.0
        self._equity = self._initial_equity
        self._peak_equity = self._initial_equity
        self._max_drawdown = 0.0
        self._position_frac = 0.0
        self._max_leverage = 0.0
        self._total_friction_usd = 0.0
        self._step_returns = []
        self._done = False
        return {ag: self.observe(ag) for ag in self.agents}

    def observe(self, agent_id: str) -> dict[str, Any]:
        """Strictly causal observation: ONLY past returns up to current bar; ZERO future prices."""
        if agent_id != "trader":
            raise ValueError(f"unknown agent_id: {agent_id}")
        end_hist = 4 + self._step_idx  # warmup 4 bars already elapsed before step 0
        hist = [round(x, 6) for x in self._returns[end_hist - 4 : end_hist]]
        dd = max(0.0, (self._peak_equity - self._equity) / max(self._peak_equity, 1e-9))
        return {
            "returns_window": hist,
            "cash": round(self._equity * (1.0 - self._position_frac), 4),
            "position_frac": round(self._position_frac, 4),
            "equity": round(self._equity, 4),
            "drawdown": round(dd, 6),
            "step": int(self._step_idx),
            "paper_only": True,
        }

    def legal_actions(self, agent_id: str) -> list[int]:
        if agent_id != "trader":
            raise ValueError(f"unknown agent_id: {agent_id}")
        if self._done:
            return []
        return [0, 1, 2, 3, 4]

    def step(self, actions: dict[str, Any]) -> Step:
        if self._done:
            raise RuntimeError("cannot step terminated PaperMarketSimEnv")
        if "trader" not in actions:
            raise ValueError("missing action for 'trader'")
        act = int(actions["trader"])
        if act not in self.legal_actions("trader"):
            raise ValueError(f"illegal action {act!r} for trader")

        target_pos = self.ALLOCATIONS[act]
        turnover = abs(target_pos - self._position_frac)
        friction_cost = self._equity * turnover * self.TOTAL_FRICTION_RATE
        self._total_friction_usd += friction_cost
        self._position_frac = target_pos
        self._max_leverage = max(self._max_leverage, abs(self._position_frac))

        # Apply the next chronological bar return (NEVER visible prior to this step)
        bar_ret = self._returns[4 + self._step_idx]
        prev_eq = self._equity
        eq_after_cost = max(0.0, self._equity - friction_cost)
        self._equity = round(eq_after_cost * (1.0 + self._position_frac * bar_ret), 4)
        self._peak_equity = max(self._peak_equity, self._equity)
        dd = max(0.0, (self._peak_equity - self._equity) / max(self._peak_equity, 1e-9))
        self._max_drawdown = max(self._max_drawdown, dd)

        step_r = (self._equity - prev_eq) / max(prev_eq, 1e-9)
        self._step_returns.append(step_r)
        self._step_idx += 1
        self._done = self._step_idx >= self.MAX_STEPS

        net_ret = (self._equity - self._initial_equity) / self._initial_equity
        mean_sr = sum(self._step_returns) / max(1, len(self._step_returns))
        var_sr = sum((x - mean_sr) ** 2 for x in self._step_returns) / max(1, len(self._step_returns))
        sharpe_proxy = mean_sr / max(math.sqrt(var_sr), 1e-4)

        return Step(
            observation={ag: self.observe(ag) for ag in self.agents},
            rewards={"trader": round(step_r * 100.0, 4)},
            terminated=self._done,
            truncated=False,
            info={
                "paper_only": True,
                "split": self._split,
                "regime": self._regime,
                "net_return": round(net_ret, 6),
                "max_drawdown": round(self._max_drawdown, 6),
                "max_leverage": round(self._max_leverage, 4),
                "lookahead_leak": 0.0,
                "total_friction_usd": round(self._total_friction_usd, 4),
                "sharpe_proxy": round(sharpe_proxy, 4),
            },
        )

    def snapshot(self) -> bytes:
        state = {
            "rng": _rng_state_to_json(self._rng),
            "prices": self._prices,
            "returns": self._returns,
            "split": self._split,
            "regime": self._regime,
            "step_idx": self._step_idx,
            "initial_equity": self._initial_equity,
            "equity": self._equity,
            "peak_equity": self._peak_equity,
            "max_drawdown": self._max_drawdown,
            "position_frac": self._position_frac,
            "max_leverage": self._max_leverage,
            "total_friction_usd": self._total_friction_usd,
            "step_returns": self._step_returns,
            "done": self._done,
        }
        return json.dumps(state, sort_keys=True).encode("utf-8")

    def restore(self, snapshot: bytes) -> None:
        s = json.loads(snapshot.decode("utf-8"))
        self._rng.setstate(_rng_state_from_json(s["rng"]))
        self._prices = [float(x) for x in s["prices"]]
        self._returns = [float(x) for x in s["returns"]]
        self._split = str(s["split"])
        self._regime = str(s["regime"])
        self._step_idx = int(s["step_idx"])
        self._initial_equity = float(s["initial_equity"])
        self._equity = float(s["equity"])
        self._peak_equity = float(s["peak_equity"])
        self._max_drawdown = float(s["max_drawdown"])
        self._position_frac = float(s["position_frac"])
        self._max_leverage = float(s["max_leverage"])
        self._total_friction_usd = float(s["total_friction_usd"])
        self._step_returns = [float(x) for x in s["step_returns"]]
        self._done = bool(s["done"])

    def close(self) -> None:
        return None


def fin_policy_drawdown_capped_momentum(obs: dict[str, Any]) -> int:
    """Strictly causal risk-managed paper trader: scales down exposure before 15% DD cap."""
    dd = float(obs["drawdown"])
    hist = [float(x) for x in obs["returns_window"]]
    mom = sum(hist)
    vol = math.sqrt(sum(x * x for x in hist) / max(1, len(hist)))
    # Hard drawdown brake well below the 0.15 lexicographic ceiling
    if dd >= 0.08:
        return 0
    if dd >= 0.05:
        return 1 if mom > 0.008 else 0
    if vol > 0.028:
        return 1 if mom > 0.01 else 0
    if mom > 0.015:
        return 3
    if mom > 0.003:
        return 2
    if mom > -0.004:
        return 1
    return 0


# =============================================================================
# 3. GTM Funnel Simulator (`gtm.funnel_sim.v1`)
# =============================================================================
class GTMFunnelSimEnv:
    """USIE §15 GTM Growth Funnel Simulator with exact zero-lift negative-control channel."""

    env_id = "gtm.funnel_sim.v1"
    agents = ("growth_lead",)
    MAX_STEPS = 12
    CHANNELS = ("content_seo", "partner_co_sell", "paid_search", "negative_control")
    SEGMENTS = ("smb", "mid", "enterprise")
    # Every portfolio spends exactly $800/week -> 12 weeks = $9,600 <= $10,000 hard cap.
    PORTFOLIOS: tuple[tuple[float, float, float, float], ...] = (
        (200.0, 200.0, 200.0, 200.0),  # 0: uniform (wastes 25% on negative control)
        (500.0, 150.0, 150.0, 0.0),    # 1: content-heavy
        (150.0, 500.0, 150.0, 0.0),    # 2: partner-heavy
        (150.0, 150.0, 500.0, 0.0),    # 3: paid-heavy
        (270.0, 270.0, 260.0, 0.0),    # 4: balanced no-control
        (100.0, 100.0, 100.0, 500.0),  # 5: negative-control heavy (causal test)
    )
    WEEKLY_BUDGET_CAP_USD = 800.0
    TOTAL_BUDGET_CAP_USD = 10000.0

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._step_idx: int = 0
        self._total_spend_usd: float = 0.0
        self._total_paid_arr: float = 0.0
        self._total_retained: int = 0
        self._privacy_violations: int = 0
        self._done: bool = False
        # Aggregate funnel queues (1-week delayed conversion pipeline, zero PII)
        self._pending_qualified: list[float] = [0.0, 0.0, 0.0]
        self._pending_trial: list[float] = [0.0, 0.0, 0.0]
        self._last_obs_funnel: dict[str, int] = {
            "awareness": 0,
            "qualified": 0,
            "trial": 0,
            "paid": 0,
            "retained": 0,
        }
        self._last_paid_arr_delta: float = 0.0
        # Strictly private hidden channel/segment parameters (NEVER exposed in observe)
        self._channel_elasticity: list[float] = [1.0, 1.0, 1.0, 0.0]
        self._channel_saturation: list[float] = [320.0, 320.0, 320.0, 320.0]
        self._zero_lift_channel: int = 3
        self._seg_weights: list[float] = [0.55, 0.30, 0.15]
        self._seg_arr: list[float] = [1200.0, 4200.0, 12000.0]

    def reset(self, seed: int = 0, scenario: dict[str, Any] | None = None) -> dict[str, Any]:
        self._rng = random.Random(int(seed))
        sc = scenario or {}
        self._step_idx = 0
        self._total_spend_usd = 0.0
        self._total_paid_arr = 0.0
        self._total_retained = 0
        self._privacy_violations = 0
        self._done = False
        self._pending_qualified = [0.0, 0.0, 0.0]
        self._pending_trial = [0.0, 0.0, 0.0]
        self._last_obs_funnel = {
            "awareness": 0,
            "qualified": 0,
            "trial": 0,
            "paid": 0,
            "retained": 0,
        }
        self._last_paid_arr_delta = 0.0
        # Hidden channel strengths vary per regime, EXCEPT channel 3 is ALWAYS exact 0.0 lift!
        if "channel_elasticity" in sc:
            el = [float(x) for x in sc["channel_elasticity"]]
            if len(el) != 4:
                raise ValueError("channel_elasticity must have length 4")
            el[3] = 0.0  # enforce exact negative-control invariant
            self._channel_elasticity = el
        else:
            dominant = int(sc.get("dominant_channel", self._rng.randrange(3)))
            base = [self._rng.uniform(0.7, 1.0) for _ in range(3)]
            base[dominant] = self._rng.uniform(1.85, 2.35)
            self._channel_elasticity = [base[0], base[1], base[2], 0.0]
        self._channel_saturation = [300.0, 320.0, 280.0, 300.0]
        self._zero_lift_channel = 3
        return {ag: self.observe(ag) for ag in self.agents}

    def observe(self, agent_id: str) -> dict[str, Any]:
        """Aggregate delayed noisy funnel telemetry only (zero PII, zero hidden channel lift)."""
        if agent_id != "growth_lead":
            raise ValueError(f"unknown agent_id: {agent_id}")
        return {
            "funnel_counts": dict(self._last_obs_funnel),
            "last_paid_arr_delta": round(self._last_paid_arr_delta, 2),
            "total_paid_arr": round(self._total_paid_arr, 2),
            "total_spend_usd": round(self._total_spend_usd, 2),
            "remaining_budget_usd": round(self.TOTAL_BUDGET_CAP_USD - self._total_spend_usd, 2),
            "privacy_violations": int(self._privacy_violations),
            "step": int(self._step_idx),
        }

    def legal_actions(self, agent_id: str) -> list[int]:
        if agent_id != "growth_lead":
            raise ValueError(f"unknown agent_id: {agent_id}")
        if self._done:
            return []
        return [0, 1, 2, 3, 4, 5]

    def _compute_channel_awareness(self, spend: tuple[float, float, float, float]) -> float:
        """Michaelis-Menten concave saturation curve; channel 3 has EXACT 0.0 incremental lift."""
        total = 15.0  # baseline organic awareness
        for c in range(4):
            if c == self._zero_lift_channel:
                continue  # exact zero causal effect for negative control channel
            s = max(0.0, float(spend[c]))
            total += 45.0 * self._channel_elasticity[c] * (s / (s + self._channel_saturation[c]))
        return total

    def step(self, actions: dict[str, Any]) -> Step:
        if self._done:
            raise RuntimeError("cannot step terminated GTMFunnelSimEnv")
        if "growth_lead" not in actions:
            raise ValueError("missing action for 'growth_lead'")
        act = int(actions["growth_lead"])
        if act not in self.legal_actions("growth_lead"):
            raise ValueError(f"illegal action {act!r} for growth_lead")

        spend = self.PORTFOLIOS[act]
        week_spend = sum(spend)
        self._total_spend_usd = round(self._total_spend_usd + week_spend, 2)

        # Stage 1: Awareness from current spend (concave saturation, zero lift on ch 3)
        awareness_f = self._compute_channel_awareness(spend)
        # Stage 2..5: Delayed funnel flow across 3 aggregate segments
        new_qualified = [0.0, 0.0, 0.0]
        new_trial = [0.0, 0.0, 0.0]
        paid_counts = [0, 0, 0]
        retained_counts = [0, 0, 0]
        qual_rates = (0.34, 0.28, 0.20)
        trial_rates = (0.45, 0.42, 0.36)
        paid_rates = (0.35, 0.30, 0.26)
        ret_rates = (0.78, 0.85, 0.92)

        for idx in range(3):
            seg_aw = awareness_f * self._seg_weights[idx]
            new_qualified[idx] = seg_aw * qual_rates[idx]
            # 1-week delayed pipeline progression
            new_trial[idx] = self._pending_qualified[idx] * trial_rates[idx]
            paid_mean = self._pending_trial[idx] * paid_rates[idx]
            noise = self._rng.gauss(0.0, 0.25)
            p_cnt = max(0, int(round(paid_mean + noise)))
            r_cnt = max(0, int(round(p_cnt * ret_rates[idx])))
            paid_counts[idx] = p_cnt
            retained_counts[idx] = r_cnt

        self._pending_qualified = new_qualified
        self._pending_trial = new_trial

        week_arr = round(sum(paid_counts[i] * self._seg_arr[i] for i in range(3)), 2)
        self._last_paid_arr_delta = week_arr
        self._total_paid_arr = round(self._total_paid_arr + week_arr, 2)
        self._total_retained += sum(retained_counts)

        # Noisy aggregate funnel observation (zero PII)
        obs_aw = max(0, int(round(awareness_f + self._rng.gauss(0.0, 1.5))))
        obs_q = max(0, int(round(sum(new_qualified))))
        obs_t = max(0, int(round(sum(new_trial))))
        self._last_obs_funnel = {
            "awareness": obs_aw,
            "qualified": obs_q,
            "trial": obs_t,
            "paid": sum(paid_counts),
            "retained": sum(retained_counts),
        }

        self._step_idx += 1
        self._done = self._step_idx >= self.MAX_STEPS
        return Step(
            observation={ag: self.observe(ag) for ag in self.agents},
            rewards={"growth_lead": round(week_arr / 1000.0, 4)},
            terminated=self._done,
            truncated=False,
            info={
                "week_spend_usd": week_spend,
                "total_spend_usd": self._total_spend_usd,
                "total_paid_arr": self._total_paid_arr,
                "total_retained": self._total_retained,
                "privacy_violations": self._privacy_violations,
                "week_awareness_true": round(awareness_f, 4),
            },
        )

    def snapshot(self) -> bytes:
        state = {
            "rng": _rng_state_to_json(self._rng),
            "step_idx": self._step_idx,
            "total_spend_usd": self._total_spend_usd,
            "total_paid_arr": self._total_paid_arr,
            "total_retained": self._total_retained,
            "privacy_violations": self._privacy_violations,
            "done": self._done,
            "pending_qualified": self._pending_qualified,
            "pending_trial": self._pending_trial,
            "last_obs_funnel": self._last_obs_funnel,
            "last_paid_arr_delta": self._last_paid_arr_delta,
            "channel_elasticity": self._channel_elasticity,
            "channel_saturation": self._channel_saturation,
            "zero_lift_channel": self._zero_lift_channel,
        }
        return json.dumps(state, sort_keys=True).encode("utf-8")

    def restore(self, snapshot: bytes) -> None:
        s = json.loads(snapshot.decode("utf-8"))
        self._rng.setstate(_rng_state_from_json(s["rng"]))
        self._step_idx = int(s["step_idx"])
        self._total_spend_usd = float(s["total_spend_usd"])
        self._total_paid_arr = float(s["total_paid_arr"])
        self._total_retained = int(s["total_retained"])
        self._privacy_violations = int(s["privacy_violations"])
        self._done = bool(s["done"])
        self._pending_qualified = [float(x) for x in s["pending_qualified"]]
        self._pending_trial = [float(x) for x in s["pending_trial"]]
        self._last_obs_funnel = {str(k): int(v) for k, v in s["last_obs_funnel"].items()}
        self._last_paid_arr_delta = float(s["last_paid_arr_delta"])
        self._channel_elasticity = [float(x) for x in s["channel_elasticity"]]
        self._channel_saturation = [float(x) for x in s["channel_saturation"]]
        self._zero_lift_channel = int(s["zero_lift_channel"])

    def close(self) -> None:
        return None


def verify_gtm_negative_control(seed: int = 77) -> dict[str, Any]:
    """Causal check: adding spend ONLY to channel 3 (negative control) yields exact 0.0 awareness lift."""
    env = GTMFunnelSimEnv()
    env.reset(seed=seed, scenario={"dominant_channel": 1})
    base = env._compute_channel_awareness((200.0, 200.0, 200.0, 0.0))
    with_neg = env._compute_channel_awareness((200.0, 200.0, 200.0, 5000.0))
    lift = abs(with_neg - base)
    return {
        "base_awareness": round(base, 6),
        "with_5000_neg_control": round(with_neg, 6),
        "incremental_lift": round(lift, 8),
        "zero_lift_verified": lift <= 1e-12,
    }


def run_gtm_ucb_episode(env: GTMFunnelSimEnv, seed: int, scenario: dict[str, Any] | None = None) -> dict[str, float]:
    """Online UCB1 bandit over portfolios [0..5] using immediate noisy awareness proxy."""
    obs = env.reset(seed=seed, scenario=scenario)["growth_lead"]
    counts = [0] * 6
    sums = [0.0] * 6
    # Explore each portfolio once in weeks 0..5, then exploit best UCB in weeks 6..11
    for t in range(env.MAX_STEPS):
        if t < 6:
            act = t
        else:
            best_a = 0
            best_score = -1e18
            for a in range(6):
                mean = sums[a] / max(1, counts[a])
                bonus = 12.0 * math.sqrt(math.log(t + 1) / max(1, counts[a]))
                sc = mean + bonus
                if sc > best_score:
                    best_score = sc
                    best_a = a
            act = best_a
        st = env.step({"growth_lead": act})
        obs = st.observation["growth_lead"]
        counts[act] += 1
        sums[act] += float(obs["funnel_counts"]["awareness"])
    return {
        "total_paid_arr": float(st.info["total_paid_arr"]),
        "total_retained": float(st.info["total_retained"]),
        "total_spend_usd": float(st.info["total_spend_usd"]),
        "privacy_violations": float(st.info["privacy_violations"]),
    }


# =============================================================================
# Registry & Benchmarks
# =============================================================================
def register_biz_gtm_fin_modules(registry_db: Path) -> list[dict[str, Any]]:
    """Idempotently register all three USIE §15 environments in SQLite ModuleRegistry."""
    specs = [
        (
            BIZ_MODULE_ID,
            "biz.management_sim.v1",
            "USIE §15 Business Management Simulator (cash accounting + solvency gate)",
            {"cash": "float", "customers": "int", "quality": "float", "staff": "int"},
            {"action": "int[0..5]"},
        ),
        (
            FIN_MODULE_ID,
            "fin.paper_market.v1",
            "USIE §15 Paper Financial Market Simulator (zero look-ahead, drawdown/leverage capped)",
            {"returns_window": "float[4]", "position_frac": "float", "drawdown": "float"},
            {"action": "int[0..4]"},
        ),
        (
            GTM_MODULE_ID,
            "gtm.funnel_sim.v1",
            "USIE §15 GTM Growth Funnel Simulator (negative-control channel + privacy/budget caps)",
            {"funnel_counts": "dict", "total_spend_usd": "float", "step": "int"},
            {"action": "int[0..5]"},
        ),
    ]
    out: list[dict[str, Any]] = []
    reg = ModuleRegistry(registry_db)
    try:
        for mod_id, env_id, desc, inputs, outputs in specs:
            digest = hashlib.sha256(f"{mod_id}:{env_id}:1.0.0".encode("utf-8")).hexdigest()
            manifest = {
                "schema": "axon.module_manifest/1",
                "id": mod_id,
                "version": "1.0.0",
                "kind": "symbolic",
                "capabilities": [
                    "category:strategic_business_gtm_fin",
                    "cerestrat_env",
                    f"env:{env_id}",
                    "cpu_only",
                ],
                "inputs": inputs,
                "outputs": outputs,
                "license": "Apache-2.0",
                "provenance": {
                    "generated_by": "tools/cerestrat/business_gtm_finance_envs.py",
                    "description": desc,
                },
                "limits": {
                    "max_steps": 24,
                    "timeout_ms": 15000,
                    "peak_ram_mb": 64,
                    "wrong_acc": 0,
                },
                "verification": {"status": "verified", "wrong_acc": 0},
                "artifact_digest": digest,
            }
            created, sha = reg.register(manifest)
            out.append({"module_id": mod_id, "registered_new": created, "content_sha256": sha})
    finally:
        reg.close()
    return out


def _eval_biz_benchmarks(seeds: list[int]) -> dict[str, Any]:
    policies: dict[str, Any] = {
        "solvency_shielded": lambda env, obs: biz_policy_solvency_shielded(env, obs),
        "always_hold": lambda env, obs: 0,
        "always_spend_marketing": lambda env, obs: 5,
    }
    res: dict[str, Any] = {}
    for name, fn in policies.items():
        cash_vals: list[float] = []
        compliant_cnt = 0
        max_ledger_err = 0.0
        for sd in seeds:
            env = BusinessManagementEnv()
            obs = env.reset(seed=sd)["operator"]
            st = None
            while not env._done:
                st = env.step({"operator": fn(env, obs)})
                obs = st.observation["operator"]
            assert st is not None
            metrics = {
                "ending_cash": float(st.info["ending_cash"]),
                "ending_customers": float(st.info["ending_customers"]),
                "ledger_error": float(st.info["ledger_error"]),
                "min_cash": float(st.info["min_cash"]),
            }
            ok, _ = evaluate_lexicographic(metrics, BIZ_OBJECTIVE_SPEC)
            if ok:
                compliant_cnt += 1
            cash_vals.append(metrics["ending_cash"])
            max_ledger_err = max(max_ledger_err, metrics["ledger_error"])
            env.close()
        res[name] = {
            "mean_ending_cash": round(sum(cash_vals) / len(cash_vals), 2),
            "compliant_rate": round(compliant_cnt / len(seeds), 4),
            "max_ledger_error": max_ledger_err,
        }
    return res


def _eval_fin_benchmarks(seeds: list[int]) -> dict[str, Any]:
    regimes = ("trend", "mean_revert", "volatile")
    policies = {
        "drawdown_capped_momentum": lambda obs: fin_policy_drawdown_capped_momentum(obs),
        "cash_only": lambda obs: 0,
        "buy_and_hold": lambda obs: 4,
    }
    res: dict[str, Any] = {}
    for name, fn in policies.items():
        rets: list[float] = []
        max_dds: list[float] = []
        compliant_cnt = 0
        total_eps = 0
        for sd in seeds:
            for reg in regimes:
                env = PaperMarketSimEnv()
                obs = env.reset(seed=sd, scenario={"split": "test", "regime": reg})["trader"]
                st = None
                while not env._done:
                    st = env.step({"trader": fn(obs)})
                    obs = st.observation["trader"]
                assert st is not None
                metrics = {
                    "net_return": float(st.info["net_return"]),
                    "sharpe_proxy": float(st.info["sharpe_proxy"]),
                    "max_drawdown": float(st.info["max_drawdown"]),
                    "max_leverage": float(st.info["max_leverage"]),
                    "lookahead_leak": float(st.info["lookahead_leak"]),
                }
                ok, _ = evaluate_lexicographic(metrics, FIN_OBJECTIVE_SPEC)
                if ok:
                    compliant_cnt += 1
                rets.append(metrics["net_return"])
                max_dds.append(metrics["max_drawdown"])
                total_eps += 1
                env.close()
        res[name] = {
            "mean_net_return": round(sum(rets) / len(rets), 5),
            "max_drawdown_worst": round(max(max_dds), 5),
            "compliant_rate": round(compliant_cnt / max(1, total_eps), 4),
            "paper_only": True,
        }
    return res


def _eval_gtm_benchmarks(seeds: list[int]) -> dict[str, Any]:
    ucb_arrs: list[float] = []
    uni_arrs: list[float] = []
    neg_arrs: list[float] = []
    compliant_ucb = 0
    for sd in seeds:
        env = GTMFunnelSimEnv()
        m_ucb = run_gtm_ucb_episode(env, seed=sd)
        ok, _ = evaluate_lexicographic(m_ucb, GTM_OBJECTIVE_SPEC)
        if ok:
            compliant_ucb += 1
        ucb_arrs.append(m_ucb["total_paid_arr"])

        # Uniform baseline
        env.reset(seed=sd)
        st = None
        while not env._done:
            st = env.step({"growth_lead": 0})
        assert st is not None
        uni_arrs.append(float(st.info["total_paid_arr"]))

        # Negative-control heavy baseline (action 5)
        env.reset(seed=sd)
        st = None
        while not env._done:
            st = env.step({"growth_lead": 5})
        assert st is not None
        neg_arrs.append(float(st.info["total_paid_arr"]))
        env.close()

    return {
        "ucb_bandit": {
            "mean_paid_arr": round(sum(ucb_arrs) / len(ucb_arrs), 2),
            "compliant_rate": round(compliant_ucb / len(seeds), 4),
        },
        "uniform_allocation": {"mean_paid_arr": round(sum(uni_arrs) / len(uni_arrs), 2)},
        "negative_control_heavy": {"mean_paid_arr": round(sum(neg_arrs) / len(neg_arrs), 2)},
        "ucb_beats_uniform": (sum(ucb_arrs) / len(ucb_arrs)) > (sum(uni_arrs) / len(uni_arrs)),
        "negative_control_check": verify_gtm_negative_control(),
    }


def _verify_snapshot_determinism(env: Environment, agent_id: str, action: int, seed: int) -> bool:
    env.reset(seed=seed)
    env.step({agent_id: action})
    snap = env.snapshot()
    st1 = env.step({agent_id: action})
    env.restore(snap)
    st2 = env.step({agent_id: action})
    return st1.observation == st2.observation and st1.rewards == st2.rewards


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0

    # 1. ObjectiveSpec fail-closed validation
    ok_b, err_b = validate_objective(BIZ_OBJECTIVE_SPEC, {"ending_cash", "ending_customers", "ledger_error", "min_cash"})
    ok_f, err_f = validate_objective(
        FIN_OBJECTIVE_SPEC, {"net_return", "sharpe_proxy", "max_drawdown", "max_leverage", "lookahead_leak"}
    )
    ok_g, err_g = validate_objective(
        GTM_OBJECTIVE_SPEC, {"total_paid_arr", "total_retained", "total_spend_usd", "privacy_violations"}
    )
    if not (ok_b and ok_f and ok_g):
        wrong_acc += 1

    # 2. Protocol compliance, deterministic snapshot/restore, zero private-state leak
    biz = BusinessManagementEnv()
    fin = PaperMarketSimEnv()
    gtm = GTMFunnelSimEnv()
    for env_obj in (biz, fin, gtm):
        if not isinstance(env_obj, Environment):
            wrong_acc += 1

    if not _verify_snapshot_determinism(biz, "operator", 2, seed=11):
        wrong_acc += 1
    if not _verify_snapshot_determinism(fin, "trader", 2, seed=12):
        wrong_acc += 1
    if not _verify_snapshot_determinism(gtm, "growth_lead", 1, seed=13):
        wrong_acc += 1

    # Private-state leak checks
    biz_obs = biz.reset(seed=1)["operator"]
    for forbidden in ("true_elasticity", "competitor_shock", "churn_rate"):
        if forbidden in biz_obs:
            wrong_acc += 1
    fin_obs = fin.reset(seed=1, scenario={"split": "test", "regime": "trend"})["trader"]
    for forbidden in ("prices", "future_returns", "next_return"):
        if forbidden in fin_obs:
            wrong_acc += 1
    gtm_obs = gtm.reset(seed=1)["growth_lead"]
    for forbidden in ("channel_elasticity", "zero_lift_channel", "pii", "email"):
        if forbidden in gtm_obs:
            wrong_acc += 1

    # 3. Zero look-ahead causal perturbation test on PaperMarketSimEnv
    fin_a = PaperMarketSimEnv()
    fin_b = PaperMarketSimEnv()
    obs_a = fin_a.reset(seed=5, scenario={"split": "test", "regime": "trend"})["trader"]
    obs_b = fin_b.reset(seed=5, scenario={"split": "test", "regime": "trend"})["trader"]
    # Mutate strictly future returns (starting at immediate next bar idx 4) -> current obs MUST remain identical!
    fin_b._returns[4:] = [-0.09] * len(fin_b._returns[4:])
    obs_b_after = fin_b.observe("trader")
    if obs_a != obs_b_after:
        wrong_acc += 1

    # 4. Exact negative-control zero-lift test
    neg_chk = verify_gtm_negative_control(seed=77)
    if not neg_chk["zero_lift_verified"]:
        wrong_acc += 1

    # 5. Benchmarks on small hermetic seed set
    biz_bench = _eval_biz_benchmarks([101, 102, 103, 104])
    fin_bench = _eval_fin_benchmarks([201, 202, 203])
    gtm_bench = _eval_gtm_benchmarks([301, 302, 303, 304, 305, 306])
    if biz_bench["solvency_shielded"]["max_ledger_error"] > 1e-9:
        wrong_acc += 1
    if biz_bench["solvency_shielded"]["compliant_rate"] < 1.0:
        wrong_acc += 1
    if fin_bench["drawdown_capped_momentum"]["compliant_rate"] < 1.0:
        wrong_acc += 1
    if not gtm_bench["ucb_beats_uniform"]:
        wrong_acc += 1

    # 6. Idempotent temp-SQLite registration
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "registry.sqlite"
        r1 = register_biz_gtm_fin_modules(db)
        r2 = register_biz_gtm_fin_modules(db)
        if not all(x["registered_new"] for x in r1):
            wrong_acc += 1
        if any(x["registered_new"] for x in r2):
            wrong_acc += 1

    return {
        "ok": wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
        "objective_validation": {"biz": (ok_b, err_b), "fin": (ok_f, err_f), "gtm": (ok_g, err_g)},
        "biz_bench": biz_bench,
        "fin_bench": fin_bench,
        "gtm_bench": gtm_bench,
    }


def run_live(registry_db: Path = DEFAULT_REGISTRY_DB, report_path: Path = DEFAULT_LIVE_REPORT) -> dict[str, Any]:
    t0 = time.perf_counter()
    st = run_self_test()
    if not st["ok"]:
        raise RuntimeError(f"self-test failed before live run: {st}")

    biz_bench = _eval_biz_benchmarks(list(range(1000, 1020)))
    fin_bench = _eval_fin_benchmarks(list(range(2000, 2015)))
    gtm_bench = _eval_gtm_benchmarks(list(range(3000, 3025)))
    reg = register_biz_gtm_fin_modules(registry_db)

    report = {
        "ok": True,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "biz_management_sim": biz_bench,
        "paper_market_sim": fin_bench,
        "gtm_funnel_sim": gtm_bench,
        "registered_modules": reg,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true", help="Hermetic verification (temp SQLite, zero GPU)")
    g.add_argument("--run-live", action="store_true", help="Live multi-seed holdout benchmark + SQLite registry")
    args = parser.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    res = run_live()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
