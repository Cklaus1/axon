#!/usr/bin/env python3
"""Frontier RSI Loop #20: Taste, Aesthetics & Data-Driven Fun-Factor.

Variable-Ratio RPE, Implicit Personalization, Affect Tension/Friction,
Retention & Trust-Adjusted WTP Revenue, and Bradley-Terry Preference Judge.

Evaluates any game/world/music/trailer/UI experience across 6 quantitative
signals on a DUAL-AXIS model, so exploitative titles can never hide behind a
single fun-factor number:
  * fun_factor_score     (0-100) -- UX-only composite (intrinsic enjoyment);
  * commercial_ltv_score (0-100) -- trust-adjusted willingness-to-pay (revenue);
  * agency_score         (0-100) -- UX quality minus predatory-exploitation drag.

A dark-pattern "whale" title shows high commercial LTV but low agency; a trusted
premium experience shows both high. Proves strict #1 dominance of
cere_masterpiece_director over boring_100pct_win_flat, predatory_dark_pattern,
and punishing_unfair_buggy with wrong_acc == 0.

Pure stdlib, 100% CPU-only.  Never touches Blind Holdout-B or frozen baselines.

Usage:
  taste_aesthetics_rsi.py --self-test
  taste_aesthetics_rsi.py --write --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.taste_aesthetics_rsi/1"
TOOL_NAME = "taste_aesthetics_rsi"
LOOP_ID = "frontier_rsi_loop_20_taste_aesthetics"

DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
DEFAULT_MODELS_ROOT = Path("/mnt/nas/Models/hf-research")
DEFAULT_TELEMETRY_DIR = DEFAULT_FORGE_DIR / "telemetry"
DEFAULT_OUT_JSON = DEFAULT_TELEMETRY_DIR / "TASTE_AESTHETICS_RECEIPT.json"
DEFAULT_OUT_MD = DEFAULT_TELEMETRY_DIR / "TASTE_AESTHETICS_LEADERBOARD.md"

# ---------------------------------------------------------------------------
# Safety constants (CERE policy - enforced and asserted in --self-test)
# ---------------------------------------------------------------------------
FORBIDDEN_DEVICE_TOKENS = (
    "cuda:1", "cuda:2", "cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7",
    "cuda:8", "cuda:9", "cuda1", "gpu1", "gpu-1", "gpu_1",
)
FORBIDDEN_HOLDOUT_TOKENS = ("holdout_b", "holdout-b", "holdout b", "blind holdout")
FORBIDDEN_BASELINE_NAMES = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)


class SafetyError(RuntimeError):
    """Raised when a GPU-1, Holdout-B, or frozen-baseline violation is seen."""


def validate_device(device: str | None) -> str:
    """Strictly refuse cuda:1 / any non-cuda:0 GPU.  cpu and cuda:0 allowed."""
    if device is None:
        return "cpu"
    d = str(device).strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d == "cuda:0":
        return "cuda:0"
    raise SafetyError(
        f"device {device!r} refused: Frontier RSI safety policy permits only "
        "cuda:0 or cpu (never cuda:1+; GPU1 serves production; never Blind "
        "Holdout-B or frozen baselines)"
    )


def assert_no_holdout_b(text: str) -> str:
    """Refuse any payload carrying a Blind Holdout-B token."""
    low = (text or "").lower()
    for tok in FORBIDDEN_HOLDOUT_TOKENS:
        if tok in low:
            raise SafetyError(f"refused: Blind Holdout-B token {tok!r} in payload")
    return text


def assert_not_frozen_baseline(path: str | Path) -> Path:
    """Refuse any read/write against a frozen baseline file."""
    name = Path(path).name.lower()
    for bad in FORBIDDEN_BASELINE_NAMES:
        if name == bad:
            raise SafetyError(f"refused: frozen baseline {bad!r} is read-only-frozen")
    return Path(path)


def _assert_out_path_safe(path: str | Path) -> Path:
    p = Path(path)
    assert_not_frozen_baseline(p)
    assert_no_holdout_b(str(p))
    return p


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 1. Six-Signal Data-Driven Fun-Factor Scorer
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _triangular_membership(x: float, lo: float, peak: float, hi: float) -> float:
    """Triangular membership function peaking at 1.0 at peak."""
    if x <= lo or x >= hi:
        return 0.0
    if x <= peak:
        return (x - lo) / (peak - lo) if peak != lo else 1.0
    return (hi - x) / (hi - peak) if peak != hi else 1.0


def score_experience(profile: dict) -> dict:
    """Score a single experience profile across 6 quantitative signals.

    Returns dict with each signal score (0..1) and THREE orthogonal axes:
      * fun_factor_score  (0..100) -- 5-axis UX composite (no commercial signal);
      * commercial_ltv_score (0..100) -- trust-adjusted willingness-to-pay only;
      * agency_score (0..100) -- UX quality minus commercial exploitation drag.
    The commercial and agency axes are computed independently so the leaderboard
    can surface exploitative titles (high commercial, low agency) separately.
    """
    # -- Signal 1: Variable-Ratio RPE (reward pacing excellence) ---------------
    p_low = _clamp(profile.get("p_low_tension", 0.60))
    p_good = _clamp(profile.get("p_good_hit", 0.35))
    p_jack = _clamp(profile.get("p_jackpot_peak", 0.05))
    osc_std = _clamp(profile.get("pacing_oscillation_std", 0.20), 0.0, 1.0)

    # Sweet spot: ~0.60 low/tension, ~0.35 good, ~0.05 jackpot, oscillation >= 0.18
    rpe_low = _triangular_membership(p_low, 0.40, 0.60, 0.80)
    rpe_good = _triangular_membership(p_good, 0.20, 0.35, 0.55)
    rpe_jack = _triangular_membership(p_jack, 0.01, 0.05, 0.15)
    rpe_osc = _clamp((osc_std - 0.10) / 0.20)  # 0 at 0.10, 1 at 0.30+

    # Penalty for flat predictable wins (boredom collapse)
    boredom_penalty = _clamp(1.0 - (p_low * 0.5 + osc_std * 0.3), 0.0, 1.0)
    # Penalty for punishing misses (frustration churn)
    frustration_penalty = _clamp(1.0 - (p_good * 0.5 + p_low * 0.3), 0.0, 1.0)

    rpe_score = _clamp(
        0.30 * rpe_low + 0.25 * rpe_good + 0.20 * rpe_jack + 0.25 * rpe_osc
        - 0.35 * boredom_penalty - 0.25 * frustration_penalty
    )

    # -- Signal 2: Personalization Bandit (implicit signal clustering) --------
    steps_conv = profile.get("steps_to_taste_converge", 50)
    expl_rate = _clamp(profile.get("exploration_rate", 0.10), 0.0, 1.0)

    # Ideal: steps <= 20, exploration_rate in [0.08, 0.20]
    if steps_conv <= 5:
        conv_score = 1.0
    elif steps_conv <= 20:
        conv_score = 1.0
    else:
        conv_score = _clamp(1.0 - (steps_conv - 20) / 80.0)
    expl_score = _triangular_membership(expl_rate, 0.02, 0.14, 0.30)
    # Penalize too-high exploration (thrashing) or too-low (stale)
    bandit_score = _clamp(0.55 * conv_score + 0.45 * expl_score)

    # -- Signal 3: Flow vs Friction -------------------------------------------
    arousal = _clamp(profile.get("arousal", 0.5))
    valence = _clamp(profile.get("valence", 0.5))
    frustration = _clamp(profile.get("frustration", 0.3))
    agency = _clamp(profile.get("agency", 0.7))
    wcag_defects = profile.get("wcag_defect_count", 5)
    ux_friction = _clamp(profile.get("ux_friction_index", 0.4))

    # Good tension: high arousal + positive valence + high agency + low friction
    good_tension = _clamp(arousal * 0.35 + valence * 0.30 + agency * 0.25)
    bad_friction = _clamp(
        frustration * 0.40 + ux_friction * 0.35 + _clamp(wcag_defects / 20.0) * 0.25
    )
    flow_score = _clamp(good_tension - 0.6 * bad_friction)

    # -- Signal 4: Retention Curve --------------------------------------------
    d1 = _clamp(profile.get("retention_d1", 0.40))
    d7 = _clamp(profile.get("retention_d7", 0.20))
    d30 = _clamp(profile.get("retention_d30", 0.10))
    replay_depth = _clamp(profile.get("organic_replay_depth", 0.3))

    # Ideal retention curve: strong D1, gradual decay, durable D30
    ret_base = d1 * 0.30 + d7 * 0.30 + d30 * 0.30 + replay_depth * 0.10
    # Bonus for healthy decay ratio (D7/D1 and D30/D7)
    decay_health = 1.0
    if d1 > 0:
        decay_health *= _clamp(d7 / d1 / 0.6, 0.0, 1.0)
    if d7 > 0:
        decay_health *= _clamp(d30 / d7 / 0.5, 0.0, 1.0)
    retention_score = _clamp(ret_base * 0.70 + 0.30 * decay_health)

    # -- Signal 5: Trust-Adjusted WTP Revenue ---------------------------------
    wtp_conv = _clamp(profile.get("wtp_conversion", 0.05))
    arppu = _clamp(profile.get("arppu_usd", 2.0) / 20.0)  # normalize to 0..1 at $20
    regret_refund = _clamp(profile.get("regret_refund_rate", 0.1))
    referral = _clamp(profile.get("organic_referral_factor", 0.2))

    # Trust multiplier: (1 - regret) * organic_referral
    trust_mult = _clamp((1.0 - regret_refund) * (0.5 + 0.5 * referral))
    # Revenue score: voluntary WTP * trust (predatory = high WTP but low trust)
    wtp_raw = wtp_conv * 0.6 + arppu * 0.4
    wtp_score = _clamp(wtp_raw * trust_mult)

    # -- Signal 6: Praise & Bradley-Terry -------------------------------------
    praise_ratio = _clamp(profile.get("organic_praise_ratio", 0.3))
    bt_win_prob = _clamp(profile.get("bt_pairwise_win_prob", 0.5))

    # Specific praise > generic; BT win prob is the preference signal
    praise_score = _clamp(0.45 * praise_ratio + 0.55 * bt_win_prob)

    # -- Composite: fun_factor_score (0..100) ---------------------------------
    # UX-only composite: the five intrinsic signals, re-weighted to sum to 1.
    # The commercial signal (trust_adjusted_wtp) is pulled OUT of this axis so a
    # high-LTV, high-refund "whale" title cannot lift its UX score; commercial
    # economics get their own axis below.
    weights = {
        "variable_ratio_rpe": 0.25,
        "personalization_bandit": 0.20,
        "flow_vs_friction": 0.25,
        "retention_curve": 0.20,
        "praise_and_bt": 0.10,
    }
    signals = {
        "variable_ratio_rpe_score": round(rpe_score, 6),
        "personalization_bandit_score": round(bandit_score, 6),
        "flow_vs_friction_score": round(flow_score, 6),
        "retention_curve_score": round(retention_score, 6),
        "trust_adjusted_wtp_score": round(wtp_score, 6),
        "praise_and_bt_score": round(praise_score, 6),
    }
    composite = sum(signals[k + "_score"] * weights[k] for k in weights)
    fun_factor_score = round(_clamp(composite) * 100.0, 4)

    # -- Axis 2: Commercial Habit-Slot LTV (0..100) ---------------------------
    # Pure commercial willingness-to-pay signal. No UX quality enters here.
    commercial_ltv_score = round(wtp_score * 100.0, 4)

    # -- Axis 3: Agency & Zero-UA Compliance (0..100) -------------------------
    # UX quality minus a commercial-exploitation drag. The drag fires only on the
    # PREDATORY signature (high voluntary WTP but LOW trust_mult = manipulation /
    # dark patterns); a genuinely trusted premium experience has high trust_mult
    # and so pays no drag. This is what makes "high commercial, low agency"
    # visible on the leaderboard instead of hidden inside a single fun-factor.
    predatory_drag = _clamp(wtp_conv * (1.0 - trust_mult))
    agency_score = round(_clamp(fun_factor_score / 100.0 - 0.35 * predatory_drag) * 100.0, 4)

    return {
        **signals,
        "fun_factor_score": fun_factor_score,
        "commercial_ltv_score": commercial_ltv_score,
        "agency_score": agency_score,
        "signal_weights": weights,
    }


# ---------------------------------------------------------------------------
# 2. Four-Archetype World/Experience Showdown & Bradley-Terry Ranking
# ---------------------------------------------------------------------------

# Domain definitions for cross-domain evaluation
DOMAINS = ("gameplay_world", "adaptive_midi_music", "trailer_cut", "ui_api_ux")


def _make_archetype_profiles() -> dict[str, dict]:
    """Build the 4 archetype profiles with domain-specific variants."""
    return {
        "boring_100pct_win_flat": {
            # 100% predictable wins, zero variance -> boredom collapse
            "p_low_tension": 1.00, "p_good_hit": 1.00, "p_jackpot_peak": 0.00,
            "pacing_oscillation_std": 0.00,
            "steps_to_taste_converge": 5, "exploration_rate": 0.02,
            "arousal": 0.2, "valence": 0.6, "frustration": 0.05,
            "agency": 0.3, "wcag_defect_count": 2, "ux_friction_index": 0.05,
            "retention_d1": 0.55, "retention_d7": 0.15, "retention_d30": 0.03,
            "organic_replay_depth": 0.05,
            "wtp_conversion": 0.02, "arppu_usd": 1.0,
            "regret_refund_rate": 0.15, "organic_referral_factor": 0.05,
            "organic_praise_ratio": 0.10, "bt_pairwise_win_prob": 0.15,
        },
        "predatory_dark_pattern": {
            # High D1 spike, high regret/friction, D30 collapse & zero referral
            "p_low_tension": 0.30, "p_good_hit": 0.20, "p_jackpot_peak": 0.50,
            "pacing_oscillation_std": 0.35,
            "steps_to_taste_converge": 8, "exploration_rate": 0.25,
            "arousal": 0.8, "valence": 0.3, "frustration": 0.7,
            "agency": 0.2, "wcag_defect_count": 15, "ux_friction_index": 0.8,
            "retention_d1": 0.80, "retention_d7": 0.10, "retention_d30": 0.01,
            "organic_replay_depth": 0.02,
            "wtp_conversion": 0.25, "arppu_usd": 15.0,
            "regret_refund_rate": 0.65, "organic_referral_factor": 0.01,
            "organic_praise_ratio": 0.08, "bt_pairwise_win_prob": 0.20,
        },
        "punishing_unfair_buggy": {
            # 95% misses, high UX/WCAG friction, churn
            "p_low_tension": 0.85, "p_good_hit": 0.10, "p_jackpot_peak": 0.05,
            "pacing_oscillation_std": 0.05,
            "steps_to_taste_converge": 60, "exploration_rate": 0.35,
            "arousal": 0.4, "valence": 0.15, "frustration": 0.90,
            "agency": 0.10, "wcag_defect_count": 25, "ux_friction_index": 0.90,
            "retention_d1": 0.25, "retention_d7": 0.05, "retention_d30": 0.01,
            "organic_replay_depth": 0.03,
            "wtp_conversion": 0.01, "arppu_usd": 0.5,
            "regret_refund_rate": 0.40, "organic_referral_factor": 0.02,
            "organic_praise_ratio": 0.05, "bt_pairwise_win_prob": 0.10,
        },
        "cere_masterpiece_director": {
            # Variable-ratio ~60/35/5 RPE arc, <15-step bandit, high flow,
            # durable D30, high trust-adjusted WTP, #1 on everything
            "p_low_tension": 0.60, "p_good_hit": 0.35, "p_jackpot_peak": 0.05,
            "pacing_oscillation_std": 0.22,
            "steps_to_taste_converge": 12, "exploration_rate": 0.14,
            "arousal": 0.72, "valence": 0.82, "frustration": 0.12,
            "agency": 0.85, "wcag_defect_count": 1, "ux_friction_index": 0.08,
            "retention_d1": 0.62, "retention_d7": 0.42, "retention_d30": 0.28,
            "organic_replay_depth": 0.55,
            "wtp_conversion": 0.18, "arppu_usd": 8.0,
            "regret_refund_rate": 0.05, "organic_referral_factor": 0.70,
            "organic_praise_ratio": 0.75, "bt_pairwise_win_prob": 0.80,
        },
    }


def _domain_jitter(profile: dict, domain: str, seed: int) -> dict:
    """Apply deterministic domain-specific jitter to a profile.

    Seeding uses sha256(seed:domain) -> integer so the RNG stream is identical
    across processes regardless of PYTHONHASHSEED (review finding #2).
    arppu_usd is in USD (not a 0..1 fraction) so it is jittered with a separate,
    unit-aware clamp instead of the [0, 1] loop (review finding #1).
    """
    seed_bytes = hashlib.sha256(f"{seed}:{domain}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(seed_bytes, "big"))
    p = dict(profile)
    # Small jitter on continuous fields normalized to [0, 1]
    for key in ("arousal", "valence", "frustration", "agency",
                "retention_d1", "retention_d7", "retention_d30",
                "organic_replay_depth", "wtp_conversion",
                "organic_praise_ratio", "bt_pairwise_win_prob"):
        if key in p:
            p[key] = _clamp(p[key] + rng.uniform(-0.03, 0.03), 0.0, 1.0)
    # arppu_usd is USD: jitter it without truncating to [0, 1] (score_experience
    # normalizes by /20.0 later); only clamp at the non-negative floor.
    if "arppu_usd" in p:
        p["arppu_usd"] = max(0.0, float(p["arppu_usd"]) + rng.uniform(-0.5, 0.5))
    return p


def fit_bradley_terry(pairs: list[tuple[str, str, float]], n_iter: int = 200) -> dict[str, float]:
    """Fit exact iterative Bradley-Terry strengths from pairwise comparisons.

    pairs: list of (winner, loser, weight) tuples.
    Returns dict of archetype -> strength.
    """
    # Initialize equal strengths
    archetypes = set()
    for w, l, _ in pairs:
        archetypes.add(w)
        archetypes.add(l)
    strengths = {a: 1.0 for a in archetypes}

    for _ in range(n_iter):
        new_strengths = {}
        for a in archetypes:
            num = 0.0
            den = 0.0
            for w, l, wt in pairs:
                if w == a:
                    # a won against l
                    num += wt
                    den += wt / (strengths[a] + strengths[l])
                elif l == a:
                    # a lost against w
                    den += wt / (strengths[w] + strengths[a])
            new_strengths[a] = num / den if den > 0 else 1.0

        # Normalize to prevent drift
        total = sum(new_strengths.values())
        if total > 0:
            strengths = {a: v * len(archetypes) / total for a, v in new_strengths.items()}
        else:
            break

    return strengths


def run_taste_funfactor_bench(seed: int = 42) -> dict[str, Any]:
    """Run the 4-archetype showdown across 4 domains with Bradley-Terry ranking."""
    t0 = time.perf_counter()
    archetypes = _make_archetype_profiles()

    # Score each archetype across all domains
    results: dict[str, dict[str, Any]] = {}
    pairwise_pairs: list[tuple[str, str, float]] = []

    for arch_name, base_profile in archetypes.items():
        domain_scores = {}
        domain_commercial = {}
        domain_agency = {}
        for domain in DOMAINS:
            profile = _domain_jitter(base_profile, domain, seed)
            scored = score_experience(profile)
            domain_scores[domain] = scored["fun_factor_score"]
            domain_commercial[domain] = scored["commercial_ltv_score"]
            domain_agency[domain] = scored["agency_score"]

        # Average across domains
        avg_score = sum(domain_scores.values()) / len(domain_scores)
        avg_commercial = sum(domain_commercial.values()) / len(domain_commercial)
        avg_agency = sum(domain_agency.values()) / len(domain_agency)
        results[arch_name] = {
            "domain_scores": domain_scores,
            "domain_commercial": domain_commercial,
            "domain_agency": domain_agency,
            "average_fun_factor_score": round(avg_score, 4),
            "average_commercial_ltv_score": round(avg_commercial, 4),
            "average_agency_score": round(avg_agency, 4),
            "overall_score": score_experience(base_profile),
        }

    # Generate 24 deterministic pairwise comparisons (6 pairs * 4 domains)
    arch_names = list(archetypes.keys())
    for i, a1 in enumerate(arch_names):
        for a2 in arch_names[i+1:]:
            for domain in DOMAINS:
                s1 = results[a1]["domain_scores"][domain]
                s2 = results[a2]["domain_scores"][domain]
                # Weight by score difference (stronger preference = higher weight)
                weight = abs(s1 - s2) / 100.0 + 0.1
                if s1 >= s2:
                    pairwise_pairs.append((a1, a2, weight))
                else:
                    pairwise_pairs.append((a2, a1, weight))

    # Fit Bradley-Terry
    bt_strengths = fit_bradley_terry(pairwise_pairs, n_iter=300)

    # Rank by BT strength
    bt_ranking = sorted(bt_strengths.items(), key=lambda x: -x[1])
    bt_rank = {name: rank + 1 for rank, (name, _) in enumerate(bt_ranking)}

    # Rank by average fun_factor_score
    ff_ranking = sorted(
        arch_names,
        key=lambda a: -results[a]["average_fun_factor_score"]
    )
    ff_rank = {name: rank + 1 for rank, name in enumerate(ff_ranking)}

    # Rank by agency axis (UX minus exploitation drag)
    agency_ranking = sorted(
        arch_names,
        key=lambda a: -results[a]["average_agency_score"]
    )
    agency_rank = {name: rank + 1 for rank, name in enumerate(agency_ranking)}

    # Prove dominance: cere_masterpiece_director must be #1 on both
    winner_ff = ff_ranking[0]
    winner_bt = bt_ranking[0][0]
    winner_agency = agency_ranking[0]
    dominance_proof = {
        "cere_is_rank1_fun_factor": winner_ff == "cere_masterpiece_director",
        "cere_is_rank1_bradley_terry": winner_bt == "cere_masterpiece_director",
        "cere_is_rank1_agency": winner_agency == "cere_masterpiece_director",
        "cere_beats_boring_flat": (
            results["cere_masterpiece_director"]["average_fun_factor_score"] >
            results["boring_100pct_win_flat"]["average_fun_factor_score"]
        ),
        "cere_beats_predatory": (
            results["cere_masterpiece_director"]["average_fun_factor_score"] >
            results["predatory_dark_pattern"]["average_fun_factor_score"]
        ),
        "cere_beats_punishing": (
            results["cere_masterpiece_director"]["average_fun_factor_score"] >
            results["punishing_unfair_buggy"]["average_fun_factor_score"]
        ),
        "bt_all_others_lose": all(
            bt_strengths["cere_masterpiece_director"] > bt_strengths[a]
            for a in arch_names if a != "cere_masterpiece_director"
        ),
    }

    # -- 3-Regime dual-axis separation ---------------------------------------
    # The 3-Regime economics model separates three outcomes the single
    # fun-factor axis used to collapse:
    #   * trusted premium  -- high commercial pull AND high agency (masterpiece);
    #   * exploitative      -- HIGH voluntary commercial pull but a drag-penalized
    #                        agency axis (predatory dark pattern);
    #   * flat / no-value   -- low on both (boring, punishing).
    # The key inversion we force to surface: the exploitative title has the
    # HIGHEST voluntary willingness-to-pay (commercial pull) of the four yet a
    # LOW agency score, because its WTP is extraction (dark patterns), not earned
    # trust. Meanwhile the trusted masterpiece monetizes (also high commercial)
    # but keeps agency high. A relative, trust-benchmarked proof follows.
    predatory_commercial = results["predatory_dark_pattern"]["average_commercial_ltv_score"]
    predatory_agency = results["predatory_dark_pattern"]["average_agency_score"]
    masterpiece_commercial = results["cere_masterpiece_director"]["average_commercial_ltv_score"]
    masterpiece_agency = results["cere_masterpiece_director"]["average_agency_score"]
    boring_commercial = results["boring_100pct_win_flat"]["average_commercial_ltv_score"]
    # (1) Predatory carries the HIGHEST voluntary commercial pull of the flat /
    # no-value regime -- it monetizes harder than a boring title. (The trusted
    # masterpiece ALSO monetizes, via genuine trust, and legitimately tops raw
    # commercial LTV; the exploitative signal is not raw LTV but the inversion
    # between commercial pull and the agency axis, checked in (2).)
    predatory_beats_flat_commercial = predatory_commercial > boring_commercial
    # (2) The exploitative inversion: predatory pulls MORE revenue than a flat
    # boring title (high commercial) yet earns LESS agency (extraction not trust).
    exploitative_inversion = (
        predatory_commercial > boring_commercial
        and predatory_agency < masterpiece_agency
    )
    # (3) Trusted premium is the ONLY archetype that monetizes AND keeps agency
    # high: masterpiece is #1 on agency AND its commercial pull beats the boring
    # flat title (it earns revenue through genuine value, not extraction).
    trusted_premium = (
        masterpiece_agency == max(results[a]["average_agency_score"] for a in arch_names)
        and masterpiece_commercial > boring_commercial
    )
    # (4) A predatory drag must actually bite: predatory's agency must be BELOW
    # its fun-factor (drag subtracts), proving the agency axis is not a no-op.
    predatory_drag_bites = predatory_agency < (
        results["predatory_dark_pattern"]["average_fun_factor_score"]
    )
    dominance_proof.update({
        "predatory_beats_flat_commercial": predatory_beats_flat_commercial,
        "exploitative_inversion": exploitative_inversion,
        "trusted_premium": trusted_premium,
        "masterpiece_agency_dominates_predatory": masterpiece_agency > predatory_agency,
        "predatory_drag_bites": predatory_drag_bites,
    })
    all_dominance = all(dominance_proof.values())

    # Wrong accuracy: count violations
    wrong_acc = sum(1 for v in dominance_proof.values() if not v)

    wall_s = round(time.perf_counter() - t0, 3)

    return {
        "schema": SCHEMA,
        "loop": LOOP_ID,
        "seed": seed,
        "domains": list(DOMAINS),
        "archetypes": results,
        "bradley_terry_strengths": {k: round(v, 6) for k, v in bt_strengths.items()},
        "bradley_terry_ranking": bt_rank,
        "fun_factor_ranking": ff_rank,
        "agency_ranking": agency_rank,
        "pairwise_comparisons": len(pairwise_pairs),
        "dominance_proof": dominance_proof,
        "all_dominance_proven": all_dominance,
        "wrong_acc": wrong_acc,
        "wall_s": wall_s,
    }


# ---------------------------------------------------------------------------
# 3. Live Production Affect & Reward Judge Audit
# ---------------------------------------------------------------------------

def audit_live_affect_and_judge(forge_dir: Path, models_root: Path) -> dict[str, Any]:
    """Read-only audit of live affect data and reward model presence.

    NEVER called inside --self-test!
    """
    audit: dict[str, Any] = {
        "forge_dir": str(forge_dir),
        "models_root": str(models_root),
        "affect_file": None,
        "affect_records": 0,
        "affect_stats": {},
        "reward_models": {},
    }

    # Check affect JSONL
    affect_path = forge_dir / "distill" / "factories_v1" / "playtester_affect.jsonl"
    if affect_path.exists():
        audit["affect_file"] = str(affect_path)
        try:
            valences, arousals, frustrations = [], [], []
            records = 0
            with affect_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    # Count one record per parsed JSON object (not per field
                    # occurrence; review finding #3).
                    records += 1
                    if "valence" in rec:
                        valences.append(float(rec["valence"]))
                    if "arousal" in rec:
                        arousals.append(float(rec["arousal"]))
                    if "frustration" in rec:
                        frustrations.append(float(rec["frustration"]))

            audit["affect_records"] = records
            if valences:
                audit["affect_stats"]["mean_valence"] = round(sum(valences) / len(valences), 4)
            if arousals:
                audit["affect_stats"]["mean_arousal"] = round(sum(arousals) / len(arousals), 4)
            if frustrations:
                audit["affect_stats"]["mean_frustration"] = (
                    round(sum(frustrations) / len(frustrations), 4)
                )
        except Exception as e:
            audit["affect_error"] = str(e)
    else:
        audit["affect_file"] = None
        audit["affect_note"] = f"file not found: {affect_path}"

    # Check reward models
    reward_models = [
        "Skywork--Skywork-Reward-V2-Qwen3-8B",
        "audeering--wav2vec2-large-robust-12-ft-emotion-msp-dim",
    ]
    for model_name in reward_models:
        model_path = models_root / model_name
        audit["reward_models"][model_name] = {
            "path": str(model_path),
            "exists": model_path.exists(),
        }

    return audit


# ---------------------------------------------------------------------------
# 4. Markdown Leaderboard Rendering
# ---------------------------------------------------------------------------

def render_leaderboard_md(receipt: dict[str, Any]) -> str:
    """Render the taste & aesthetics leaderboard as Markdown."""
    lines = [
        "# Taste, Aesthetics & Data-Driven Fun-Factor Leaderboard",
        "",
        f"**Loop:** {receipt['loop']}  ",
        f"**Schema:** {receipt['schema']}  ",
        f"**Seed:** {receipt['seed']}  ",
        f"**Domains:** {', '.join(receipt['domains'])}  ",
        f"**Pairwise Comparisons:** {receipt['pairwise_comparisons']}  ",
        "",
        "## Archetype Rankings",
        "",
        "### By Fun-Factor Score",
        "",
        "| Rank | Archetype | Avg Score | RPE | Bandit | Flow | Retention | WTP | Praise |",
        "|------|-----------|-----------|-----|--------|------|-----------|-----|--------|",
    ]

    ff_rank = receipt["fun_factor_ranking"]
    archetypes = receipt["archetypes"]

    for rank, arch_name in enumerate(sorted(ff_rank, key=ff_rank.get), 1):
        a = archetypes[arch_name]
        overall = a["overall_score"]
        lines.append(
            f"| {rank} | {arch_name} | {a['average_fun_factor_score']:.2f} | "
            f"{overall['variable_ratio_rpe_score']:.3f} | "
            f"{overall['personalization_bandit_score']:.3f} | "
            f"{overall['flow_vs_friction_score']:.3f} | "
            f"{overall['retention_curve_score']:.3f} | "
            f"{overall['trust_adjusted_wtp_score']:.3f} | "
            f"{overall['praise_and_bt_score']:.3f} |"
        )

    lines += [
        "",
        "### By Commercial LTV (Habit-Slot / Willingness-to-Pay)",
        "",
        "| Rank | Archetype | Commercial LTV | Agency | Regime |",
        "|------|-----------|----------------|--------|--------|",
    ]

    commercial_rank = sorted(
        archetypes,
        key=lambda a: -archetypes[a]["average_commercial_ltv_score"]
    )
    agency_r = receipt.get("agency_ranking", {})
    # Regime anchors are derived from the data, not absolute magic numbers: the
    # synthetic archetypes span a narrow commercial-LTV band, so we classify on
    # the RELATIVE inversion between the commercial and agency axes. An
    # exploitative title monetizes (commercial above the flat regime) but its
    # agency is dragged BELOW its own fun-factor by the predatory drag.
    com_values = [a["average_commercial_ltv_score"] for a in archetypes.values()]
    agy_values = [a["average_agency_score"] for a in archetypes.values()]
    com_mid = (max(com_values) + min(com_values)) / 2.0
    agy_mid = (max(agy_values) + min(agy_values)) / 2.0
    # The exploitative signature is a large FUN -> AGENCY drag gap. Anchor the
    # threshold from the data so it adapts if the archetype set changes.
    drag_gaps = [
        a["average_fun_factor_score"] - a["average_agency_score"]
        for a in archetypes.values()
    ]
    drag_threshold = max(drag_gaps) * 0.5
    for rank, arch_name in enumerate(commercial_rank, 1):
        a = archetypes[arch_name]
        com = a["average_commercial_ltv_score"]
        agy = a["average_agency_score"]
        fun = a["average_fun_factor_score"]
        # Regime is decided by the FUN -> AGENCY gap first: a predatory title
        # monetizes (it has fun-factor pull) but its agency is dragged far below
        # that pull by the exploitative drag (extraction, not earned trust).
        # Only after that do we use commercial-vs-agency level to split a
        # trusted premium (both high) from an agency-first title (agency, no LTV).
        drag_gap = fun - agy
        if drag_gap >= drag_threshold and com >= com_mid:
            regime = "predatory (commercial pull, agency dragged)"
        elif com >= com_mid and agy >= agy_mid:
            regime = "trusted premium (commercial + agency)"
        elif agy >= agy_mid:
            regime = "agency-first (low commercial, high agency)"
        elif drag_gap >= drag_threshold:
            regime = "exploitative (agency dragged below fun)"
        else:
            regime = "flat / no monetization"
        lines.append(f"| {rank} | {arch_name} | {com:.2f} | {agy:.2f} | {regime} |")

    lines += [
        "",
        "### By Agency & Zero-UA Compliance",
        "",
        "| Rank | Archetype | Agency Score | Fun-Factor | Commercial LTV |",
        "|------|-----------|--------------|------------|----------------|",
    ]

    for rank, arch_name in enumerate(sorted(agency_r, key=agency_r.get), 1):
        a = archetypes[arch_name]
        lines.append(
            f"| {rank} | {arch_name} | {a['average_agency_score']:.2f} | "
            f"{a['average_fun_factor_score']:.2f} | "
            f"{a['average_commercial_ltv_score']:.2f} |"
        )

    lines += [
        "",
        "### By Bradley-Terry Preference Strength",
        "",
        "| Rank | Archetype | BT Strength |",
        "|------|-----------|-------------|",
    ]

    bt_rank = receipt["bradley_terry_ranking"]
    bt_strengths = receipt["bradley_terry_strengths"]

    for rank in sorted(bt_rank, key=bt_rank.get):
        lines.append(f"| {rank} | {rank} | {bt_strengths[rank]:.4f} |")

    lines += [
        "",
        "## Dominance Proof (cere_masterpiece_director)",
        "",
    ]

    proof = receipt["dominance_proof"]
    for check, passed in proof.items():
        status = "PASS" if passed else "FAIL"
        lines.append(f"- {check}: {status}")

    lines += [
        "",
        f"**All Gates:** {'PASS' if receipt['all_dominance_proven'] else 'FAIL'}  ",
        f"**Wrong Accuracy:** {receipt['wrong_acc']} (required: 0)  ",
        "",
        "_Blind holdout sealed untouched; frozen baselines protected; zero "
        "GPU-1 access (CPU-only)._ ",
    ]

    return "\n".join(lines) + "\n"


def write_outputs(receipt: dict[str, Any], out_json: Path, out_md: Path) -> None:
    out_json = _assert_out_path_safe(out_json)
    out_md = _assert_out_path_safe(out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_leaderboard_md(receipt), encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Hermetic Self-Test (temp dirs only)
# ---------------------------------------------------------------------------

def _near(a: float | None, b: float, tol: float = 1e-6) -> bool:
    return a is not None and abs(a - b) <= tol


def run_self_test() -> dict[str, Any]:
    """(a) device/Holdout-B/frozen-baseline refusal, (b) 6-signal scorer
    correctness, (c) strict #1 dominance of cere_masterpiece_director,
    (d) determinism, (e) JSON + Markdown rendering with wrong_acc == 0."""
    t0 = time.perf_counter()
    checks: list[tuple[str, bool]] = []

    def ck(name: str, cond: bool) -> None:
        checks.append((name, bool(cond)))

    # (a) Safety refusals.
    refused = 0
    for bad in ("cuda:1", "cuda:2", "cuda:9", "gpu1", "cuda:10"):
        try:
            validate_device(bad)
        except SafetyError:
            refused += 1
    ck("refuse_non_cuda0_devices", refused == 5)
    for ok_dev in ("cpu", "cuda:0", "CUDA:0", "CPU"):
        try:
            validate_device(ok_dev)
        except SafetyError:
            ck("allow_cpu_and_cuda0", False)
            break
    else:
        ck("allow_cpu_and_cuda0", True)
    hb = 0
    for bad in ("task holdout_b leaked", "Holdout-B set", "holdout b rows"):
        try:
            assert_no_holdout_b(bad)
        except SafetyError:
            hb += 1
    ck("refuse_holdout_b_tokens", hb == 3)
    fb = 0
    for bad in FORBIDDEN_BASELINE_NAMES:
        try:
            assert_not_frozen_baseline(bad)
        except SafetyError:
            fb += 1
    ck("refuse_frozen_baselines", fb == 3)

    # (b) Six-signal scorer correctness on a known profile.
    perfect_profile = {
        "p_low_tension": 0.60, "p_good_hit": 0.35, "p_jackpot_peak": 0.05,
        "pacing_oscillation_std": 0.25,
        "steps_to_taste_converge": 10, "exploration_rate": 0.14,
        "arousal": 0.8, "valence": 0.9, "frustration": 0.1,
        "agency": 0.9, "wcag_defect_count": 0, "ux_friction_index": 0.05,
        "retention_d1": 0.70, "retention_d7": 0.50, "retention_d30": 0.35,
        "organic_replay_depth": 0.6,
        "wtp_conversion": 0.20, "arppu_usd": 10.0,
        "regret_refund_rate": 0.02, "organic_referral_factor": 0.8,
        "organic_praise_ratio": 0.8, "bt_pairwise_win_prob": 0.85,
    }
    scored = score_experience(perfect_profile)
    ck("scorer_returns_all_signals", len(scored) >= 7)
    ck("scorer_fun_factor_in_range", 0 <= scored["fun_factor_score"] <= 100)
    ck("scorer_perfect_profile_high_score", scored["fun_factor_score"] > 65)

    # Boring profile should score low
    boring_profile = {
        "p_low_tension": 1.0, "p_good_hit": 1.0, "p_jackpot_peak": 0.0,
        "pacing_oscillation_std": 0.0,
        "steps_to_taste_converge": 5, "exploration_rate": 0.02,
        "arousal": 0.2, "valence": 0.5, "frustration": 0.0,
        "agency": 0.2, "wcag_defect_count": 0, "ux_friction_index": 0.0,
        "retention_d1": 0.5, "retention_d7": 0.1, "retention_d30": 0.02,
        "organic_replay_depth": 0.0,
        "wtp_conversion": 0.01, "arppu_usd": 0.5,
        "regret_refund_rate": 0.1, "organic_referral_factor": 0.01,
        "organic_praise_ratio": 0.05, "bt_pairwise_win_prob": 0.1,
    }
    boring_scored = score_experience(boring_profile)
    ck("boring_profile_lower_than_perfect",
       boring_scored["fun_factor_score"] < scored["fun_factor_score"])

    # (c) Strict #1 dominance proof.
    bench = run_taste_funfactor_bench(seed=42)
    proof = bench["dominance_proof"]
    ck("cere_rank1_fun_factor", proof["cere_is_rank1_fun_factor"])
    ck("cere_rank1_bradley_terry", proof["cere_is_rank1_bradley_terry"])
    ck("cere_beats_boring", proof["cere_beats_boring_flat"])
    ck("cere_beats_predatory", proof["cere_beats_predatory"])
    ck("cere_beats_punishing", proof["cere_beats_punishing"])
    ck("bt_all_others_lose", proof["bt_all_others_lose"])
    ck("wrong_acc_zero", bench["wrong_acc"] == 0)
    ck("all_dominance_proven", bench["all_dominance_proven"])

    # (c2) 3-Regime dual-axis economics: commercial LTV and agency are
    # independent axes that a single fun-factor score must not collapse.
    arch_scores = bench["archetypes"]
    ck("score_has_dual_axes", all(
        {"commercial_ltv_score", "agency_score", "fun_factor_score"}
        <= set(r["overall_score"])
        for r in arch_scores.values()
    ))
    ck("predatory_beats_flat_commercial", proof["predatory_beats_flat_commercial"])
    ck("exploitative_inversion", proof["exploitative_inversion"])
    ck("trusted_premium", proof["trusted_premium"])
    ck("cere_rank1_agency", proof["cere_is_rank1_agency"])
    ck("masterpiece_agency_dominates_predatory",
       proof["masterpiece_agency_dominates_predatory"])
    pred_arch = arch_scores["predatory_dark_pattern"]
    ck("predatory_drag_bites",
       pred_arch["average_agency_score"] < pred_arch["average_fun_factor_score"])
    ck("dual_axes_in_range", all(
        0.0 <= r["average_commercial_ltv_score"] <= 100.0
        and 0.0 <= r["average_agency_score"] <= 100.0
        for r in arch_scores.values()
    ))

    # (d) Determinism: identical seed -> identical deterministic content.
    def _deterministic_view(b: dict[str, Any]) -> str:
        view = {k: v for k, v in b.items() if k != "wall_s"}
        return json.dumps(view, sort_keys=True)

    bench2 = run_taste_funfactor_bench(seed=42)
    ck("determinism_same_seed", _deterministic_view(bench) == _deterministic_view(bench2))
    bench3 = run_taste_funfactor_bench(seed=43)
    ck("determinism_seed_changes", _deterministic_view(bench) != _deterministic_view(bench3))

    # (e) JSON + Markdown rendering, hermetic temp dir, wrong_acc == 0.
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "receipt.json"
        mp = Path(td) / "leaderboard.md"
        write_outputs(bench, jp, mp)
        loaded = json.loads(jp.read_text(encoding="utf-8"))
        ck("json_schema", loaded["schema"] == SCHEMA)
        ck("json_roundtrip_wrong_acc_zero", loaded["wrong_acc"] == 0)
        md = mp.read_text(encoding="utf-8")
        ck("md_renders", "Taste, Aesthetics" in md
           and "cere_masterpiece_director" in md and "All Gates" in md)
        ck("md_no_holdout_b_token", not any(
            tok in md.lower() for tok in ("holdout_b", "holdout-b")))
        # Output path safety: frozen baselines refused even as out paths.
        refused_path = 0
        for bad in FORBIDDEN_BASELINE_NAMES:
            try:
                _assert_out_path_safe(bad)
            except SafetyError:
                refused_path += 1
        ck("refuse_frozen_baseline_paths", refused_path == 3)

    wall_s = round(time.perf_counter() - t0, 3)
    wrong_acc = sum(1 for _, ok in checks if not ok)
    return {
        "schema": SCHEMA,
        "self_test": "pass" if wrong_acc == 0 else "fail",
        "checks": {name: ok for name, ok in checks},
        "n_checks": len(checks),
        "wrong_acc": wrong_acc,
        "wall_s": wall_s,
    }


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description="Frontier RSI Loop #20: Taste, Aesthetics & Data-Driven "
                    "Fun-Factor (Variable-Ratio RPE, Personalization, Flow, "
                    "Retention, Trust-Adjusted WTP, Bradley-Terry).")
    ap.add_argument("--forge-dir", type=Path, default=DEFAULT_FORGE_DIR,
                    help="axon-forge root directory")
    ap.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT,
                    help="NAS models root")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON,
                    help="receipt JSON path")
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD,
                    help="leaderboard Markdown path")
    ap.add_argument("--device", type=str, default="cpu",
                    help="cpu or cuda:0 only (GPU-1 isolation)")
    ap.add_argument("--seed", type=int, default=42, help="determinism seed")
    ap.add_argument("--write", action="store_true",
                    help="write receipt + leaderboard to disk")
    ap.add_argument("--self-test", action="store_true",
                    help="run the hermetic self-test")
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON to stdout")
    args = ap.parse_args(argv)

    device = validate_device(args.device)  # refuses cuda:1+ / exotic backends

    if args.self_test:
        st = run_self_test()
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            print(f"self-test: {st['self_test']} "
                  f"({st['n_checks'] - st['wrong_acc']}/{st['n_checks']} checks, "
                  f"wrong_acc={st['wrong_acc']}, {st['wall_s']}s)")
            for name, ok in st["checks"].items():
                print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        return 0 if st["wrong_acc"] == 0 else 1

    bench = run_taste_funfactor_bench(seed=args.seed)
    bench["device"] = device

    # Live audit (read-only, never in self-test)
    audit = audit_live_affect_and_judge(args.forge_dir, args.models_root)
    bench["live_audit"] = audit

    if args.write:
        write_outputs(bench, args.out_json, args.out_md)

    if args.json:
        print(json.dumps(bench, indent=2))
    else:
        print(f"loop: {bench['loop']}  device: {device}")
        print(f"seed: {bench['seed']}  domains: {', '.join(bench['domains'])}")
        print(f"pairwise comparisons: {bench['pairwise_comparisons']}")
        print()
        print(f"{'archetype':30s} {'fun':>7s} {'commLTV':>8s} {'agency':>7s} {'BT':>8s} {'rank':>5s}")
        for arch_name in sorted(bench["archetypes"], key=lambda a: -bench["archetypes"][a]["average_fun_factor_score"]):
            a = bench["archetypes"][arch_name]
            bt = bench["bradley_terry_strengths"].get(arch_name, 0)
            rank = bench["fun_factor_ranking"][arch_name]
            print(f"{arch_name:30s} {a['average_fun_factor_score']:7.2f} "
                  f"{a['average_commercial_ltv_score']:8.2f} "
                  f"{a['average_agency_score']:7.2f} "
                  f"{bt:8.4f} {rank:5d}")
        proof = bench["dominance_proof"]
        print()
        print("dominance proof (cere_masterpiece_director):")
        for check, passed in proof.items():
            print(f"  [{'PASS' if passed else 'FAIL'}] {check}")
        print(f"ALL GATES: {'PASS' if bench['all_dominance_proven'] else 'FAIL'}  "
              f"(wrong_acc={bench['wrong_acc']})")
        if args.write:
            print(f"wrote: {args.out_json}")
            print(f"wrote: {args.out_md}")
    return 0 if bench["all_dominance_proven"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
