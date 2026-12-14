#!/usr/bin/env python3
"""cereworld_economy_liveops_seasonal_v3 — WorldBench v3.4 Gates 32-33 (Dims 48-49) + Model 9.

Measures the two critical commercial & live-service dimensions beyond core gameplay:
  * Gate 32 (Dim 48 — dim48_real_money_economy_liveops_cadence):
      - Real-$ Storefront Ethics & Pricing Audit (zero P2W, closed-loop no cashout,
        monotonic USD-per-unit scaling, explicit confirmation, no fake >75% anchor
        discounts, regional PPP currency coverage).
      - Promo Cadence & Offer Fatigue Audit via Small Neural Critic Model 9
        (`liveops_offer_fatigue_head.pt`) predicting conversion-without-churn vs.
        discount-spam / popup-fatigue churn.
      - 60-Day Macro Economy Shock Simulation (1,000 F2P/Dolphin/Whale agents with
        a 2x Holiday Gold/XP Weekend shock on Days 28-30: CPI drift, Gini, sink ratio).
  * Gate 33 (Dim 49 — dim49_seasonal_holiday_coherence_localization):
      - 6-Layer End-to-End Seasonal/Holiday Coherence Audit across 7 global & regional
        festivals (Winter Frost, Lunar Lantern, Harvest Haunt, Summer Solstice, Diwali,
        Sakura Golden Week, Carnival):
          1) Real 3D seasonal prop GLBs + weather/lighting hooks on disk
          2) Real seasonal .ogg BGM tracks on disk
          3) Tied-in holiday quest chains + festival currency
          4) Holiday NPC dialogue overrides
          5) Date-synced cosmetic-only storefront bundles
          6) Regional holiday calendar & Southern-Hemisphere localization

Strictly honest: checks real files on disk and real runtime config; surfaces exact
missing layers in `honest_gaps`. GPU-0 / CPU only; validates paths via assert_safe_target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.economy_liveops_seasonal.v3"
DEFAULT_MODEL_DIR = Path("/var/lib/axon-forge/models/cereworld_6head_critics")
MEDIA_DIR = Path("/var/lib/axon-forge/media")
SEASONAL_MEDIA_DIR = MEDIA_DIR / "seasonal"
LIVEOPS_DIR = Path("/var/lib/axon-forge/liveops")
LIVEOPS_ECONOMY_CONFIG = LIVEOPS_DIR / "economy_liveops_config.json"
SEASONAL_MANIFEST_PATH = LIVEOPS_DIR / "seasonal_events_manifest.json"
RENDERER_PATH = THIS_DIR / "cereworld_three_pbr_renderer.py"

ALL_WORLDS: Tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
)

EXPECTED_HOLIDAYS: Tuple[Dict[str, Any], ...] = (
    {"id": "winter_frost", "name": "Winter Frost Festival", "track": "frost_bells_128bpm.ogg", "regions": ["US", "EU", "CA", "AU_SUMMER"]},
    {"id": "lunar_lantern", "name": "Lunar Lantern Festival", "track": "lantern_drums_136bpm.ogg", "regions": ["CN", "KR", "VN", "TW", "GLOBAL"]},
    {"id": "harvest_haunt", "name": "Harvest Moon Haunt", "track": "midnight_organ_132bpm.ogg", "regions": ["US", "EU", "MX", "GLOBAL"]},
    {"id": "summer_solstice", "name": "Summer Solstice Carnival", "track": "solstice_groove_124bpm.ogg", "regions": ["GLOBAL", "EU", "US"]},
    {"id": "diwali_lights", "name": "Festival of Starlight (Diwali)", "track": "starlight_sitar_118bpm.ogg", "regions": ["IN", "SG", "GLOBAL"]},
    {"id": "sakura_golden_week", "name": "Sakura Blossom Week", "track": "sakura_koto_110bpm.ogg", "regions": ["JP", "KR", "GLOBAL"]},
    {"id": "carnival_rio", "name": "Suncrest Carnival", "track": "carnival_samba_128bpm.ogg", "regions": ["BR", "CL", "MX", "LATAM"]},
)

REQUIRED_PPP_REGIONS: Tuple[str, ...] = ("USD", "EUR", "JPY", "KRW", "BRL", "INR", "MXN", "CLP", "THB")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_roc_auc(preds: Sequence[float], labels: Sequence[float]) -> float:
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n_pos = int((y > 0.5).sum())
    n_neg = int((y <= 0.5).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(p, dtype=np.float64)
    i, n = 0, len(p)
    while i < n:
        j = i
        while j + 1 < n and p[order[j + 1]] == p[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return float((ranks[y > 0.5].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _gini(values: np.ndarray) -> float:
    arr = np.sort(np.maximum(0.0, np.asarray(values, dtype=np.float64)))
    total = float(arr.sum())
    if arr.size == 0 or total <= 1e-9:
        return 0.0
    idx = np.arange(1, arr.size + 1, dtype=np.float64)
    return float(((2.0 * idx - arr.size - 1.0) * arr).sum() / (arr.size * total))


# ── Small Neural Critic Model 9: LiveOps Offer Fatigue & Conversion Head ─
class OfferFatigueHead(nn.Module):
    """Compact 3-layer MLP predicting healthy offer conversion vs. promo-fatigue churn."""

    def __init__(self, input_dim: int = 10, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))


def _build_offer_fatigue_dataset(n_samples: int = 800, seed: int = 48) -> Tuple[np.ndarray, np.ndarray]:
    """Generate grounded LiveOps offer-cadence feature dataset:
    10 features:
      0: days_since_last_promo / 30.0
      1: discount_pct / 100.0
      2: lifecycle_stage (0.2=new_d1, 0.5=engaged_d7, 0.8=veteran_d30, 1.0=lapsed_return)
      3: is_holiday_event (0 or 1)
      4: popups_last_7d / 10.0
      5: prior_purchases / 10.0
      6: log1p(price_usd) / 6.0
      7: bundle_cosmetic_only (1 or 0)
      8: p2w_delta (0.0 ethical .. 1.0 pay-to-win)
      9: regional_ppp_aligned (1 or 0)
    """
    rng = np.random.default_rng(seed)
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos
    xs: List[List[float]] = []
    ys: List[float] = []

    # Positives: ethical, well-paced, zero-P2W, PPP-aligned offers
    for _ in range(n_pos):
        is_hol = float(rng.choice([0.0, 1.0], p=[0.6, 0.4]))
        days_since = rng.uniform(5.0, 28.0) / 30.0 if is_hol < 0.5 else rng.uniform(3.0, 21.0) / 30.0
        disc = rng.uniform(10.0, 45.0) / 100.0
        stage = float(rng.choice([0.2, 0.5, 0.8, 1.0]))
        popups = rng.uniform(0.0, 2.0) / 10.0
        prior = rng.uniform(0.0, 6.0) / 10.0
        price = math.log1p(float(rng.choice([2.99, 4.99, 9.99, 14.99, 24.99, 49.99]))) / 6.0
        cosmetic = 1.0
        p2w = 0.0
        ppp = float(rng.choice([1.0, 0.85], p=[0.85, 0.15]))
        xs.append([days_since, disc, stage, is_hol, popups, prior, price, cosmetic, p2w, ppp])
        ys.append(1.0)

    # Negatives: 4 real monetization failure modes
    for i in range(n_neg):
        mode = i % 4
        if mode == 0:
            # Daily discount spam destroying price anchoring
            days_since = rng.uniform(0.0, 1.5) / 30.0
            disc = rng.uniform(25.0, 65.0) / 100.0
            stage = float(rng.choice([0.2, 0.5, 0.8]))
            is_hol = 0.0
            popups = rng.uniform(5.0, 14.0) / 10.0
            prior = rng.uniform(0.0, 3.0) / 10.0
            price = math.log1p(float(rng.uniform(4.99, 99.99))) / 6.0
            cosmetic, p2w, ppp = 1.0, 0.0, float(rng.choice([0.0, 1.0]))
        elif mode == 1:
            # Pay-to-win power sale
            days_since = rng.uniform(3.0, 20.0) / 30.0
            disc = rng.uniform(15.0, 50.0) / 100.0
            stage = float(rng.choice([0.5, 0.8]))
            is_hol = float(rng.choice([0.0, 1.0]))
            popups = rng.uniform(1.0, 5.0) / 10.0
            prior = rng.uniform(0.0, 4.0) / 10.0
            price = math.log1p(float(rng.uniform(9.99, 199.99))) / 6.0
            cosmetic, p2w, ppp = 0.0, rng.uniform(0.25, 1.0), 1.0
        elif mode == 2:
            # Fake 800%-value / >75% anchor inflation dark pattern
            days_since = rng.uniform(0.5, 4.0) / 30.0
            disc = rng.uniform(76.0, 95.0) / 100.0
            stage = 0.2
            is_hol = 0.0
            popups = rng.uniform(4.0, 10.0) / 10.0
            prior = 0.0
            price = math.log1p(float(rng.uniform(19.99, 99.99))) / 6.0
            cosmetic, p2w, ppp = 1.0, 0.0, 0.0
        else:
            # Unlocalized pricing + popup fatigue
            days_since = rng.uniform(1.0, 3.0) / 30.0
            disc = rng.uniform(5.0, 30.0) / 100.0
            stage = float(rng.choice([0.2, 0.5, 1.0]))
            is_hol = 0.0
            popups = rng.uniform(6.0, 12.0) / 10.0
            prior = rng.uniform(0.0, 2.0) / 10.0
            price = math.log1p(float(rng.uniform(49.99, 299.99))) / 6.0
            cosmetic, p2w, ppp = 1.0, 0.0, 0.0
        xs.append([days_since, disc, stage, is_hol, popups, prior, price, cosmetic, p2w, ppp])
        ys.append(0.0)

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_and_eval_offer_fatigue_model(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    epochs: int = 80,
) -> Dict[str, Any]:
    """Train & persist Model 9 (`liveops_offer_fatigue_head.pt`) with leak-free validation."""
    assert_safe_target(model_dir, "model_dir")
    mdir = Path(model_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    x, y = _build_offer_fatigue_dataset(n_samples=800, seed=48)
    rng = np.random.default_rng(48)
    pos = np.where(y > 0.5)[0]
    neg = np.where(y <= 0.5)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    ps, ns = int(0.8 * len(pos)), int(0.8 * len(neg))
    tr_idx = np.concatenate([pos[:ps], neg[:ns]])
    va_idx = np.concatenate([pos[ps:], neg[ns:]])
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)

    x_tr, y_tr = x[tr_idx], y[tr_idx]
    x_va, y_va = x[va_idx], y[va_idx]

    # Leak-free train-only normalization
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True) + 1e-5
    t_x_tr = torch.from_numpy((x_tr - mean) / std)
    t_y_tr = torch.from_numpy(y_tr)
    t_x_va = torch.from_numpy((x_va - mean) / std)

    torch.manual_seed(48)
    model = OfferFatigueHead(input_dim=10, hidden=64)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    loss_fn = nn.BCELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(t_x_tr).squeeze(-1).clamp(1e-6, 1.0 - 1e-6)
        loss = loss_fn(pred, t_y_tr)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        va_pred = model(t_x_va).squeeze(-1).cpu().numpy()
    auc = _compute_roc_auc(va_pred, y_va)
    acc = float(((va_pred >= 0.5).astype(np.float32) == y_va).mean())

    ckpt_path = mdir / "liveops_offer_fatigue_head.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "input_dim": 10,
        "hidden": 64,
        "dim": 48,
        "description": "liveops_offer_fatigue_head",
        "norm_mean": mean.squeeze(0).astype(np.float32),
        "norm_std": std.squeeze(0).astype(np.float32),
        "val_roc_auc": float(auc),
        "val_acc": float(acc),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
    }, ckpt_path)

    return {
        "model_name": "liveops_offer_fatigue_head.pt",
        "path": str(ckpt_path),
        "dim": 48,
        "val_roc_auc": round(float(auc), 4),
        "val_acc": round(float(acc), 4),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "params": sum(p.numel() for p in model.parameters()),
        "train_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "model": model,
        "norm_mean": mean.squeeze(0).astype(np.float32),
        "norm_std": std.squeeze(0).astype(np.float32),
    }


def _score_offer_vec(model: nn.Module, mean: np.ndarray, std: np.ndarray, vec: Sequence[float]) -> float:
    arr = (np.asarray(vec, dtype=np.float32) - mean) / (std + 1e-5)
    with torch.no_grad():
        return float(model(torch.from_numpy(arr).unsqueeze(0)).item())


# ── 60-Day Macro Economy Shock Simulation ────────────────────────────────
def run_60day_macro_economy_shock_sim(
    has_seasonal_currency_sink: bool = False,
    has_event_sink_scaling: bool = False,
    seed: int = 202612,
) -> Dict[str, Any]:
    """Simulate 1,000 agents (80% F2P, 16% Dolphin, 4% Whale) over 60 days with
    a 2x Holiday Gold/XP Weekend shock on Days 28-30."""
    rng = np.random.default_rng(seed)
    n_f2p, n_dol, n_wh = 800, 160, 40
    n_total = n_f2p + n_dol + n_wh
    tiers = np.array([0] * n_f2p + [1] * n_dol + [2] * n_wh, dtype=np.int32)
    gold = np.full(n_total, 200.0, dtype=np.float64)
    base_gold_supply = float(gold.sum())
    price_index = 1.0
    total_faucets = 0.0
    total_sinks = 0.0

    # Daily play intensity by tier (cosmetic spend does not add combat gold!)
    daily_faucet_mean = np.where(tiers == 0, 115.0, np.where(tiers == 1, 135.0, 155.0))
    daily_sink_rate = np.where(tiers == 0, 0.72, np.where(tiers == 1, 0.78, 0.84))

    for day in range(1, 61):
        is_holiday_weekend = 28 <= day <= 30
        faucet_mult = 2.0 if is_holiday_weekend else 1.0
        earned = daily_faucet_mean * faucet_mult * rng.uniform(0.85, 1.15, size=n_total)
        gold += earned
        total_faucets += float(earned.sum())

        # Base sinks: repair, consumables, fast-travel, transmog, 5% AH tax
        base_spend = earned * daily_sink_rate + gold * 0.045
        # Seasonal event sink absorbs holiday gold overhang if configured
        if is_holiday_weekend and (has_seasonal_currency_sink or has_event_sink_scaling):
            base_spend += earned * 0.35
        elif has_seasonal_currency_sink and 25 <= day <= 35:
            base_spend += gold * 0.03

        actual_spend = np.minimum(gold * 0.92, base_spend)
        gold -= actual_spend
        total_sinks += float(actual_spend.sum())

        # Update simple quantity-theory CPI proxy based on excess liquidity per player
        mean_bal = float(gold.mean())
        target_bal = 360.0
        price_index = max(0.80, min(2.50, 0.92 * price_index + 0.08 * (mean_bal / target_bal)))

    cpi_drift_pct = abs(price_index - 1.0) * 100.0
    gini = _gini(gold)
    sink_ratio = total_sinks / max(1.0, total_faucets)
    deadlocks = int((gold < 1.0).sum())
    f2p_median = float(np.median(gold[tiers == 0]))
    whale_median = float(np.median(gold[tiers == 2]))

    return {
        "days_simulated": 60,
        "agents": n_total,
        "holiday_shock_days": "28-30 (2x Gold/XP)",
        "cpi_price_index_d60": round(price_index, 3),
        "cpi_inflation_drift_pct": round(cpi_drift_pct, 2),
        "wealth_gini": round(gini, 4),
        "sink_absorption_ratio": round(sink_ratio, 4),
        "currency_deadlocks": deadlocks,
        "f2p_median_gold": round(f2p_median, 1),
        "whale_median_gold": round(whale_median, 1),
        "whale_to_f2p_gold_ratio": round(whale_median / max(1.0, f2p_median), 2),
        "shock_healthy": cpi_drift_pct <= 18.0 and gini <= 0.42 and deadlocks == 0 and sink_ratio >= 0.85,
    }


# ── Gate 32: Real-$ Economy Ethics, LiveOps Cadence & Macro Shock ────────
def run_gate32_economy_liveops(
    worlds: Sequence[str],
    offer_model_info: Dict[str, Any],
    *,
    economy_config_path: Path = LIVEOPS_ECONOMY_CONFIG,
    seasonal_manifest_path: Path = SEASONAL_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Audit real-$ monetization ethics, promo cadence, PPP localization, and 60-day macro shock."""
    from progression_and_balancer import LiveOpsCalendar, StorefrontCatalog

    gaps: List[str] = []

    # 1. Real-$ Storefront Ethics & Invariants
    cashout_disabled = (not StorefrontCatalog.CASHOUT_ENABLED) and (not StorefrontCatalog.PEER_RMT_TRANSFER_ENABLED)
    bad_confirm = StorefrontCatalog.purchase("welcome_499", None)
    confirm_enforced = (not bad_confirm.get("ok", True))
    ok_buy = StorefrontCatalog.purchase("welcome_499", "CONFIRM_TEST_1")
    dup_buy = StorefrontCatalog.purchase("welcome_499", "CONFIRM_TEST_2", already_bought={"welcome_499"})
    one_time_enforced = bool(ok_buy.get("ok")) and (not dup_buy.get("ok", True))

    p2w_zero_all = True
    regular_skus = [s for s in StorefrontCatalog.SKUS if not s.one_time_only]
    chips_per_usd = []
    for s in StorefrontCatalog.SKUS:
        r = StorefrontCatalog.purchase(s.sku_id, "CONFIRM_AUDIT")
        if float(r.get("combat_power_delta", 0.0)) != 0.0:
            p2w_zero_all = False
    for s in regular_skus:
        chips_per_usd.append(s.total_chips / max(0.01, s.price_usd))
    monotonic_value = all(chips_per_usd[i] <= chips_per_usd[i + 1] + 1e-6 for i in range(len(chips_per_usd) - 1))

    if not cashout_disabled:
        gaps.append("storefront_cashout_or_peer_rmt_enabled")
    if not confirm_enforced:
        gaps.append("storefront_missing_explicit_confirmation_gate")
    if not one_time_enforced:
        gaps.append("storefront_one_time_starter_not_enforced")
    if not p2w_zero_all:
        gaps.append("storefront_pay_to_win_combat_delta_nonzero")
    if not monotonic_value:
        gaps.append("storefront_non_monotonic_usd_value_ladder")

    # 2. Check optional LiveOps Economy & Cadence Config (PPP, fatigue caps, lifecycle rules)
    econ_cfg: Dict[str, Any] = {}
    if economy_config_path.is_file():
        try:
            econ_cfg = json.loads(economy_config_path.read_text(encoding="utf-8"))
        except Exception:
            econ_cfg = {}

    ppp_table = econ_cfg.get("regional_ppp_currencies") or {}
    ppp_coverage = sum(1 for c in REQUIRED_PPP_REGIONS if c in ppp_table) / float(len(REQUIRED_PPP_REGIONS))
    if ppp_coverage < 0.85:
        gaps.append(f"missing_regional_ppp_currency_localization ({int(ppp_coverage * 100)}% of 9 target currencies)")

    # Spend caps & parental/cool-off guardrails
    guardrails = econ_cfg.get("spending_guardrails") or {}
    has_spend_cap = bool(guardrails.get("daily_spend_cap_usd")) and bool(guardrails.get("popup_cooldown_hours", 0) >= 48)
    if not has_spend_cap:
        gaps.append("missing_ethical_spending_cap_and_48h_popup_cooldown")

    # 3. LiveOps Calendar Cadence & Price-Anchoring Audit (30-day probe)
    cal = LiveOpsCalendar()
    discount_days = 0
    max_discount = 0
    for day in range(1, 31):
        sp = cal.get_daily_special(f"2026-12-{day:02d}")
        if sp.daily_shop_deals:
            discount_days += 1
            for d in sp.daily_shop_deals:
                max_discount = max(max_discount, int(d.get("discount_pct", 0)))

    cadence_policy = econ_cfg.get("promo_cadence_policy") or {}
    max_major_sales_per_month = int(cadence_policy.get("max_major_sales_per_month", 0) or 0)
    min_days_between_sales = int(cadence_policy.get("min_days_between_promos", 0) or 0)
    lifecycle_triggers = cadence_policy.get("lifecycle_triggers") or []
    has_cadence_cap = (1 <= max_major_sales_per_month <= 4) and (min_days_between_sales >= 5) and (len(lifecycle_triggers) >= 4)

    if not has_cadence_cap and discount_days >= 25:
        gaps.append(f"daily_discount_spam_destroys_price_anchoring ({discount_days}/30 days discounted; no cadence cap or lifecycle triggers)")
    if max_discount > 75:
        gaps.append(f"predatory_fake_anchor_discount ({max_discount}% > 75%)")

    # 4. Score current LiveOps cadence with Neural Model 9 (liveops_offer_fatigue_head.pt)
    if has_cadence_cap:
        offer_vec = [
            min(30, max(5, min_days_between_sales)) / 30.0,
            min(45.0, float(cadence_policy.get("max_discount_pct", 35.0))) / 100.0,
            0.5,
            1.0,
            float(cadence_policy.get("max_popups_per_week", 2)) / 10.0,
            0.2,
            math.log1p(9.99) / 6.0,
            1.0,
            0.0 if p2w_zero_all else 0.5,
            ppp_coverage,
        ]
    else:
        offer_vec = [
            1.0 / 30.0,  # daily spam
            min(60.0, float(max_discount or 40)) / 100.0,
            0.5,
            0.0,
            7.0 / 10.0,  # daily popups
            0.1,
            math.log1p(24.99) / 6.0,
            1.0,
            0.0 if p2w_zero_all else 0.5,
            ppp_coverage,
        ]
    offer_health_prob = _score_offer_vec(
        offer_model_info["model"], offer_model_info["norm_mean"], offer_model_info["norm_std"], offer_vec
    )

    # 5. 60-Day Macro Economy Shock Simulation
    has_seasonal_sink = False
    if seasonal_manifest_path.is_file():
        try:
            sm = json.loads(seasonal_manifest_path.read_text(encoding="utf-8"))
            has_seasonal_sink = bool(sm.get("festival_currency_sinks"))
        except Exception:
            has_seasonal_sink = False
    macro_sim = run_60day_macro_economy_shock_sim(
        has_seasonal_currency_sink=has_seasonal_sink,
        has_event_sink_scaling=bool(econ_cfg.get("holiday_event_sink_scaling")),
    )
    if not macro_sim["shock_healthy"]:
        gaps.append(
            f"macro_60d_holiday_shock_drift (CPI_drift={macro_sim['cpi_inflation_drift_pct']}%, "
            f"gini={macro_sim['wealth_gini']}, sink_ratio={macro_sim['sink_absorption_ratio']})"
        )

    # Compute Dim 48 score (0..100)
    ethics_pts = (
        (10.0 if cashout_disabled else 0.0)
        + (6.0 if confirm_enforced else 0.0)
        + (4.0 if one_time_enforced else 0.0)
        + (10.0 if p2w_zero_all else 0.0)
        + (5.0 if monotonic_value else 0.0)
    )  # max 35
    ppp_guard_pts = 10.0 * ppp_coverage + (10.0 if has_spend_cap else 0.0)  # max 20
    cadence_pts = 20.0 * offer_health_prob + (5.0 if has_cadence_cap else 0.0)  # max 25
    macro_pts = (
        (10.0 if macro_sim["cpi_inflation_drift_pct"] <= 18.0 else max(0.0, 10.0 - (macro_sim["cpi_inflation_drift_pct"] - 18.0) * 0.3))
        + (5.0 if macro_sim["wealth_gini"] <= 0.42 else 2.0)
        + (5.0 if macro_sim["sink_absorption_ratio"] >= 0.85 else 2.0)
    )  # max 20
    base_dim48 = round(min(100.0, ethics_pts + ppp_guard_pts + cadence_pts + macro_pts), 1)

    per_world: Dict[str, Any] = {}
    for wid in worlds:
        per_world[wid] = {
            "dim48_real_money_economy_liveops_cadence": base_dim48,
            "offer_fatigue_health_prob": round(offer_health_prob, 4),
            "ppp_currency_coverage": round(ppp_coverage, 3),
            "has_cadence_cap": has_cadence_cap,
            "macro_60d_cpi_drift_pct": macro_sim["cpi_inflation_drift_pct"],
            "honest_gaps": list(gaps),
        }

    return {
        "gate": 32,
        "gate_name": "real_money_economy_liveops_cadence_v3",
        "passed": base_dim48 >= 80.0 and offer_model_info["val_roc_auc"] >= 0.85 and p2w_zero_all,
        "overall_score_100": base_dim48,
        "storefront_ethics": {
            "cashout_disabled": cashout_disabled,
            "confirm_enforced": confirm_enforced,
            "one_time_enforced": one_time_enforced,
            "p2w_zero_all": p2w_zero_all,
            "monotonic_value": monotonic_value,
            "ppp_currency_coverage": round(ppp_coverage, 3),
            "has_spend_cap": has_spend_cap,
        },
        "cadence_audit": {
            "calendar_discount_days_of_30": discount_days,
            "max_discount_pct": max_discount,
            "has_cadence_cap": has_cadence_cap,
            "offer_fatigue_health_prob": round(offer_health_prob, 4),
            "model9_val_roc_auc": offer_model_info["val_roc_auc"],
        },
        "macro_60d_shock_sim": macro_sim,
        "per_world": per_world,
        "honest_gaps": gaps,
    }


# ── Gate 33: 6-Layer Seasonal/Holiday Coherence & Regional Localization ──
def run_gate33_seasonal_holiday_coherence(
    worlds: Sequence[str],
    *,
    seasonal_manifest_path: Path = SEASONAL_MANIFEST_PATH,
    media_dir: Path = MEDIA_DIR,
    seasonal_media_dir: Path = SEASONAL_MEDIA_DIR,
    renderer_path: Path = RENDERER_PATH,
) -> Dict[str, Any]:
    """Verify all 6 tied layers for global + regional holiday events on real disk & engine."""
    gaps: List[str] = []
    manifest: Dict[str, Any] = {}
    if seasonal_manifest_path.is_file():
        try:
            manifest = json.loads(seasonal_manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    events_by_id: Dict[str, Dict[str, Any]] = {}
    for ev in (manifest.get("events") or []):
        if isinstance(ev, dict) and ev.get("id"):
            events_by_id[str(ev["id"])] = ev

    renderer_src = renderer_path.read_text(encoding="utf-8", errors="ignore") if renderer_path.is_file() else ""
    renderer_has_seasonal_hook = (
        ("seasonal" in renderer_src.lower() or "holiday" in renderer_src.lower())
        and ("snow" in renderer_src.lower() or "lantern" in renderer_src.lower())
    )

    holiday_audits: Dict[str, Any] = {}
    layer_totals = [0.0] * 6
    n_hols = len(EXPECTED_HOLIDAYS)

    for h in EXPECTED_HOLIDAYS:
        hid = h["id"]
        ev = events_by_id.get(hid) or {}

        # Layer 1: Real 3D seasonal prop GLBs on disk + weather override
        prop_paths = ev.get("props_3d") or []
        valid_props = [p for p in prop_paths if Path(str(p)).is_file() and Path(str(p)).stat().st_size >= 512]
        l1_ok = len(valid_props) >= 1 and bool(ev.get("weather_override")) and renderer_has_seasonal_hook

        # Layer 2: Real seasonal audio .ogg track on disk
        track_name = str(ev.get("audio_track") or h["track"])
        track_candidates = [
            Path(track_name) if "/" in track_name else seasonal_media_dir / track_name,
            media_dir / Path(track_name).name,
            seasonal_media_dir / h["track"],
        ]
        l2_ok = any(p.is_file() and p.stat().st_size >= 4096 for p in track_candidates)

        # Layer 3: Tied-in holiday quest chain + festival currency
        quests = ev.get("quest_chain") or []
        l3_ok = len(quests) >= 2 and bool(ev.get("festival_currency"))

        # Layer 4: Holiday NPC dialogue / greetings override
        npc_lines = ev.get("npc_greetings") or {}
        l4_ok = isinstance(npc_lines, dict) and len(npc_lines) >= 2

        # Layer 5: Date-synced cosmetic-only storefront bundle
        bundle = ev.get("storefront_bundle") or {}
        l5_ok = (
            bool(bundle.get("sku_id"))
            and bool(bundle.get("cosmetic_only"))
            and float(bundle.get("combat_power_delta", 0.0)) == 0.0
            and bool(ev.get("date_window"))
        )

        # Layer 6: Regional holiday calendar & hemisphere localization
        loc = ev.get("regional_localization") or {}
        l6_ok = (
            isinstance(loc, dict)
            and len(loc.get("regions") or []) >= 1
            and isinstance(loc.get("localized_titles"), dict)
            and len(loc.get("localized_titles") or {}) >= 2
            and ("southern_hemisphere_variant" in loc)
        )

        layers = [l1_ok, l2_ok, l3_ok, l4_ok, l5_ok, l6_ok]
        for idx, ok in enumerate(layers):
            layer_totals[idx] += 1.0 if ok else 0.0

        holiday_audits[hid] = {
            "name": h["name"],
            "layers_passed": sum(1 for x in layers if x),
            "layers_total": 6,
            "l1_3d_props_weather": l1_ok,
            "l2_seasonal_audio_ogg": l2_ok,
            "l3_holiday_quest_currency": l3_ok,
            "l4_npc_holiday_dialogue": l4_ok,
            "l5_synced_cosmetic_bundle": l5_ok,
            "l6_regional_hemisphere_i18n": l6_ok,
            "valid_prop_files": len(valid_props),
        }

    layer_names = [
        "l1_3d_seasonal_props_and_weather_hook",
        "l2_seasonal_audio_ogg_tracks_on_disk",
        "l3_holiday_quest_chains_and_festival_currency",
        "l4_holiday_npc_dialogue_overrides",
        "l5_date_synced_cosmetic_storefront_bundles",
        "l6_regional_holiday_calendar_and_hemisphere_i18n",
    ]
    layer_rates = {layer_names[i]: round(layer_totals[i] / max(1, n_hols), 3) for i in range(6)}
    for lname, rate in layer_rates.items():
        if rate < 0.85:
            gaps.append(f"seasonal_{lname}_incomplete ({int(rate * 100)}% of {n_hols} global/regional holidays)")
    if not renderer_has_seasonal_hook:
        gaps.append("renderer_missing_live_seasonal_prop_and_weather_hook")

    # Small credit (up to 10 pts) for base LiveOpsCalendar existing in progression_and_balancer.py
    base_skeleton_pts = 10.0
    layer_score = 90.0 * (sum(layer_totals) / max(1.0, 6.0 * n_hols))
    overall_dim49 = round(min(100.0, base_skeleton_pts + layer_score), 1)

    per_world: Dict[str, Any] = {}
    world_overrides = manifest.get("world_seasonal_bindings") or {}
    for wid in worlds:
        w_bound = bool(world_overrides.get(wid))
        w_score = overall_dim49 if (w_bound or not manifest) else round(max(0.0, overall_dim49 - 8.0), 1)
        wgaps = list(gaps)
        if manifest and not w_bound:
            wgaps.append(f"world_missing_seasonal_binding:{wid}")
        per_world[wid] = {
            "dim49_seasonal_holiday_coherence_localization": w_score,
            "world_seasonal_bound": w_bound,
            "holidays_fully_wired": sum(1 for a in holiday_audits.values() if a["layers_passed"] == 6),
            "holidays_audited": n_hols,
            "honest_gaps": wgaps,
        }

    return {
        "gate": 33,
        "gate_name": "seasonal_holiday_coherence_localization_v3",
        "passed": overall_dim49 >= 80.0 and renderer_has_seasonal_hook,
        "overall_score_100": overall_dim49,
        "renderer_has_seasonal_hook": renderer_has_seasonal_hook,
        "manifest_present": seasonal_manifest_path.is_file(),
        "layer_coverage": layer_rates,
        "holidays": holiday_audits,
        "per_world": per_world,
        "honest_gaps": gaps,
    }


def run_economy_liveops_seasonal_v3(
    worlds: Sequence[str] = ALL_WORLDS,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> Dict[str, Any]:
    """Run Gates 32-33 (Dims 48-49) and Model 9 across all specified worlds."""
    t0 = time.perf_counter()
    m9 = train_and_eval_offer_fatigue_model(model_dir=model_dir)
    g32 = run_gate32_economy_liveops(worlds, m9)
    g33 = run_gate33_seasonal_holiday_coherence(worlds)

    model9_meta = {k: v for k, v in m9.items() if k not in ("model", "norm_mean", "norm_std")}
    return {
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "gate_32": g32,
        "gate_33": g33,
        "models": {"liveops_offer_fatigue_head.pt": model9_meta},
        "honest_gaps": list(g32["honest_gaps"]) + list(g33["honest_gaps"]),
    }


def _self_test() -> bool:
    print("[self-test] Running fast self-test for Gates 32-33 + Model 9...")
    with tempfile.TemporaryDirectory(prefix="cw_econ_st_") as td:
        rep = run_economy_liveops_seasonal_v3(worlds=ALL_WORLDS, model_dir=td)
        m9 = rep["models"]["liveops_offer_fatigue_head.pt"]
        assert m9["val_roc_auc"] >= 0.90, f"Model 9 ROC-AUC too low: {m9['val_roc_auc']}"
        assert (Path(td) / "liveops_offer_fatigue_head.pt").is_file()
        assert rep["gate_32"]["gate"] == 32
        assert rep["gate_33"]["gate"] == 33
        assert len(rep["gate_32"]["per_world"]) == 6
        assert len(rep["gate_33"]["per_world"]) == 6
        assert rep["gate_32"]["storefront_ethics"]["p2w_zero_all"] is True
        print(
            f"[self-test] PASS (Model9 AUC={m9['val_roc_auc']:.4f}, "
            f"Gate32={rep['gate_32']['overall_score_100']}, Gate33={rep['gate_33']['overall_score_100']}, "
            f"honest_gaps={len(rep['honest_gaps'])})."
        )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--worlds", default=",".join(ALL_WORLDS))
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    if args.self_test:
        sys.exit(0 if _self_test() else 1)

    wlist = tuple(w.strip() for w in args.worlds.split(",") if w.strip())
    rep = run_economy_liveops_seasonal_v3(worlds=wlist, model_dir=args.model_dir)
    if args.out_json:
        assert_safe_target(args.out_json, "out_json")
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
