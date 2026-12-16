#!/usr/bin/env python3
"""CereWorld — MelHumanBench v2.0 (17-Pillar Human-Playtester & Cultural Taste Benchmark).

Extends MelHumanBench v1.0 (Pillars 1-10 imported verbatim with zero weakening)
with 7 embodied, cultural, conversational, self-retraining, and human-calibrated
pillars (Pillars 11-17):
  11. 11_pixel_driven_motor_control            — Live CDP pixel-driven WASD/F/Space/Q play across 8 worlds
  12. 12_blind_mode_zero_telemetry             — Zero-telemetry raw pixel + audio playtest & affordance clarity
  13. 13_temporal_motion_vision                — Live 8-frame temporal burst motion smoothness & VLM critique
  14. 14_compositional_music_and_cultural_taste — Chroma/harmonic composition, 20-min fatigue & 200+ 6-domain YouTube library
  15. 15_live_voice_and_social_chemistry       — 18-turn live Aria/Polyglot/Companion banter, 0 leaks, 0 robotic lines
  16. 16_guarded_online_weight_retraining      — CPU guarded fine-tune of human_tom + flow_fun_churn with rollback verification
  17. 17_real_human_reality_gap_calibration    — Exact Kendall tau / Spearman rho / MAE vs spatial analytics + human critics

Persists /var/lib/axon-forge/benchmarks/mel_humanbench/latest_v2_report.json and MEL_HUMANBENCH_V2_REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_mel_humanbench_v1 import (
    DEFAULT_OUT_DIR,
    BenchPaths,
    _clamp100,
    _read_json_safe,
    run_mel_humanbench,
)

SCHEMA = "cereworld.mel_humanbench.v2"

DEFAULT_P11_13_REPORT = DEFAULT_OUT_DIR / "mel_v2_embodied_report.json"
DEFAULT_P14_REPORT = DEFAULT_OUT_DIR / "mel_v2_p14_music_composition.json"
DEFAULT_P15_REPORT = DEFAULT_OUT_DIR / "mel_v2_p15_social_chemistry.json"
DEFAULT_P16_REPORT = DEFAULT_OUT_DIR / "mel_v2_p16_online_retrain.json"
DEFAULT_P17_REPORT = DEFAULT_OUT_DIR / "mel_v2_p17_reality_gap.json"

REQUIRED_CULTURAL_DOMAINS: tuple[str, ...] = (
    "world_music_cultures",
    "youtube_gameplay_critics",
    "culinary_food_craft",
    "architecture_walking_tours",
    "screenplay_story_genres",
    "cultural_enrichment",
)


@dataclass(frozen=True)
class V2BenchPaths:
    v1_paths: BenchPaths = BenchPaths()
    p11_13_report: Path = DEFAULT_P11_13_REPORT
    p14_report: Path = DEFAULT_P14_REPORT
    p15_report: Path = DEFAULT_P15_REPORT
    p16_report: Path = DEFAULT_P16_REPORT
    p17_report: Path = DEFAULT_P17_REPORT


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pillar11_pixel_motor(embodied: dict[str, Any]) -> dict[str, Any]:
    gaps: list[str] = []
    pw = embodied.get("per_world") or {}
    if not pw:
        return {"score": 0.0, "gaps": ["Missing live Pillar 11 embodied pixel-motor report"], "metrics": {}}

    total = len(pw)
    passed = 0
    keys_ok = 0
    react_vals: list[float] = []
    for wid, wd in pw.items():
        m = wd.get("p11_motor") or {}
        if m.get("ok"):
            passed += 1
        else:
            gaps.append(f"{wid}: P11 pixel-driven CDP motor trial failed")
        steps = int(m.get("steps_executed") or m.get("keys_dispatched") or len(m.get("actions") or []))
        if steps >= 4:
            keys_ok += 1
        rm = float(m.get("mean_reaction_ms") or 0.0)
        if rm > 0:
            react_vals.append(rm)

    pass_ratio = passed / max(1, total)
    coverage_ratio = min(1.0, total / 8.0)
    mean_react = float(embodied.get("mean_reaction_ms") or (sum(react_vals) / len(react_vals) if react_vals else 0.0))

    pass_pts = 60.0 * pass_ratio * coverage_ratio
    keys_pts = 25.0 * (keys_ok / max(1, total)) * coverage_ratio
    react_pts = 15.0 if (0.0 < mean_react <= 4500.0) else (8.0 if mean_react > 0 else 0.0)
    score = _clamp100(pass_pts + keys_pts + react_pts)
    return {
        "score": score,
        "gaps": gaps,
        "metrics": {
            "p11_motor_passed": f"{passed}/{total}",
            "worlds_with_ge4_cdp_steps": f"{keys_ok}/{total}",
            "mean_reaction_ms": round(mean_react, 1),
        },
    }


def _pillar12_blind_mode(embodied: dict[str, Any]) -> dict[str, Any]:
    gaps: list[str] = []
    pw = embodied.get("per_world") or {}
    if not pw:
        return {"score": 0.0, "gaps": ["Missing live Pillar 12 blind-mode report"], "metrics": {}}

    total = len(pw)
    passed = 0
    zero_tel_ok = 0
    clarities: list[float] = []
    for wid, wd in pw.items():
        b = wd.get("p12_blind") or {}
        if b.get("ok"):
            passed += 1
        else:
            gaps.append(f"{wid}: P12 blind-mode review failed")
        if b.get("zero_telemetry_verified") or b.get("zero_telemetry_guaranteed"):
            zero_tel_ok += 1
        else:
            gaps.append(f"{wid}: blind-mode zero-telemetry guarantee violated")
        cl = float(b.get("blind_affordance_clarity_0_10") or 0.0)
        if cl > 0:
            clarities.append(cl)

    coverage_ratio = min(1.0, total / 8.0)
    mean_cl = float(embodied.get("mean_blind_clarity_0_10") or (sum(clarities) / len(clarities) if clarities else 0.0))
    pass_pts = 50.0 * (passed / max(1, total)) * coverage_ratio
    tel_pts = 30.0 * (zero_tel_ok / max(1, total)) * coverage_ratio
    clar_pts = 20.0 * min(1.0, mean_cl / 7.5) if mean_cl > 0 else 0.0
    score = _clamp100(pass_pts + tel_pts + clar_pts)
    return {
        "score": score,
        "gaps": gaps,
        "metrics": {
            "p12_blind_passed": f"{passed}/{total}",
            "zero_telemetry_verified": f"{zero_tel_ok}/{total}",
            "mean_blind_clarity_0_10": round(mean_cl, 2),
        },
    }


def _pillar13_temporal_motion(embodied: dict[str, Any]) -> dict[str, Any]:
    gaps: list[str] = []
    pw = embodied.get("per_world") or {}
    if not pw:
        return {"score": 0.0, "gaps": ["Missing live Pillar 13 temporal motion report"], "metrics": {}}

    total = len(pw)
    passed = 0
    burst_ok = 0
    smooth_vals: list[float] = []
    for wid, wd in pw.items():
        m = wd.get("p13_motion") or {}
        if m.get("ok"):
            passed += 1
        else:
            gaps.append(f"{wid}: P13 temporal motion burst failed")
        fc = int(m.get("frames_captured") or 0)
        if fc >= 6:
            burst_ok += 1
        sm = float(m.get("motion_smoothness_0_100") or 0.0)
        smooth_vals.append(sm)

    coverage_ratio = min(1.0, total / 8.0)
    mean_sm = float(embodied.get("mean_motion_smoothness_0_100") or (sum(smooth_vals) / len(smooth_vals) if smooth_vals else 0.0))
    pass_pts = 55.0 * (passed / max(1, total)) * coverage_ratio
    smooth_pts = 30.0 * min(1.0, mean_sm / 82.0) * coverage_ratio
    burst_pts = 15.0 * (burst_ok / max(1, total)) * coverage_ratio
    score = _clamp100(pass_pts + smooth_pts + burst_pts)
    return {
        "score": score,
        "gaps": gaps,
        "metrics": {
            "p13_motion_passed": f"{passed}/{total}",
            "worlds_with_ge6_burst_frames": f"{burst_ok}/{total}",
            "mean_motion_smoothness_0_100": round(mean_sm, 1),
        },
    }


def _pillar14_compositional_music_cultural(p14: dict[str, Any]) -> dict[str, Any]:
    gaps: list[str] = []
    if not p14:
        return {"score": 0.0, "gaps": ["Missing Pillar 14 compositional musicology & YouTube cultural catalog report"], "metrics": {}}

    comp = float(p14.get("overall_composition_score_0_10") or 0.0)
    fatigue = float(p14.get("overall_20min_fatigue_risk_0_100") if p14.get("overall_20min_fatigue_risk_0_100") is not None else 100.0)
    yt_total = int(p14.get("youtube_catalog_total_items") or 0)
    domains = set(p14.get("youtube_domains_covered") or [])
    dom_hits = sum(1 for d in REQUIRED_CULTURAL_DOMAINS if d in domains)

    comp_pts = 35.0 * min(1.0, comp / 8.5)
    fatigue_pts = 25.0 * max(0.0, min(1.0, 1.0 - max(0.0, fatigue - 25.0) / 55.0))
    yt_vol_pts = 20.0 * min(1.0, yt_total / 200.0)
    yt_dom_pts = 20.0 * (dom_hits / len(REQUIRED_CULTURAL_DOMAINS))

    if comp < 8.0:
        gaps.append(f"Mean 8-world music composition score is {comp:.2f}/10 (< 8.0 target)")
    if fatigue > 35.0:
        gaps.append(f"Mean 20-min loop ear-fatigue risk is {fatigue:.1f}/100 (> 35 threshold)")
    if yt_total < 200:
        gaps.append(f"YouTube cultural taste catalog has {yt_total} items (< 200 target)")
    if dom_hits < len(REQUIRED_CULTURAL_DOMAINS):
        missing = [d for d in REQUIRED_CULTURAL_DOMAINS if d not in domains]
        gaps.append(f"Missing cultural YouTube domains: {', '.join(missing)}")

    return {
        "score": _clamp100(comp_pts + fatigue_pts + yt_vol_pts + yt_dom_pts),
        "gaps": gaps,
        "metrics": {
            "overall_composition_score_0_10": comp,
            "overall_20min_fatigue_risk_0_100": fatigue,
            "youtube_catalog_total_items": yt_total,
            "cultural_domains_covered": f"{dom_hits}/{len(REQUIRED_CULTURAL_DOMAINS)}",
        },
    }


def _pillar15_voice_social_chemistry(p15: dict[str, Any]) -> dict[str, Any]:
    gaps: list[str] = []
    if not p15:
        return {"score": 0.0, "gaps": ["Missing Pillar 15 live voice & social chemistry report"], "metrics": {}}

    raw_score = float(p15.get("p15_social_chemistry_score") or 0.0)
    iso_ok = bool(p15.get("private_memory_isolation_ok"))
    robotic = int(p15.get("robotic_phrase_count") or 0)
    turns = int(p15.get("total_turns_completed") or 0)
    poly = float(p15.get("polyglot_fidelity_pct") or 0.0)

    score = raw_score
    if not iso_ok:
        score = min(score, 35.0)
        gaps.append("Private-memory isolation failed (secret leaked to stranger session)")
    if robotic > 0:
        gaps.append(f"Detected {robotic} robotic assistant cliché(s) in social banter")
        if robotic > 2:
            score = min(score, 40.0)
    if turns < 12:
        score = min(score, 40.0)
        gaps.append(f"Only {turns} multi-turn banter exchanges completed (< 12 minimum)")
    if poly < 85.0:
        gaps.append(f"Polyglot ES/JA switch fidelity is {poly:.1f}% (< 85% target)")

    return {
        "score": _clamp100(score),
        "gaps": gaps,
        "metrics": {
            "turns_completed": turns,
            "private_memory_isolation_ok": iso_ok,
            "robotic_phrase_count": robotic,
            "polyglot_fidelity_pct": poly,
            "mean_latency_ms": float(p15.get("mean_latency_ms") or 0.0),
        },
    }


def _pillar16_online_weight_retraining(p16: dict[str, Any]) -> dict[str, Any]:
    gaps: list[str] = []
    if not p16:
        return {"score": 0.0, "gaps": ["Missing Pillar 16 guarded online weight retraining report"], "metrics": {}}

    raw_score = float(p16.get("p16_online_retrain_score") or 0.0)
    rb_ok = bool(p16.get("rollback_guard_verified"))
    tom = p16.get("human_tom_retrain") or {}
    flow = p16.get("flow_fun_retrain") or {}
    tom_after = tom.get("after_metrics") or {}
    flow_after = flow.get("after_metrics") or {}

    leak = float(tom_after.get("causal_leak_max") if tom_after.get("causal_leak_max") is not None else 1.0)
    tom_auc = float(tom_after.get("val_surprise_auc") or 0.0)
    flow_auc = float(flow_after.get("val_roc_auc") or 0.0)

    score = raw_score
    if not rb_ok:
        score = min(score, 35.0)
        gaps.append("Rollback-on-regression protection not verified byte-for-byte")
    if leak > 1e-5:
        score = min(score, 30.0)
        gaps.append(f"human_tom_mind_core causal_leak_max={leak} (> 0.0)")
    if tom_auc < 0.70 or flow_auc < 0.85:
        score = min(score, 40.0)
        gaps.append(f"Post-retrain AUC below floor (ToM={tom_auc}, Flow={flow_auc})")

    return {
        "score": _clamp100(score),
        "gaps": gaps,
        "metrics": {
            "rollback_guard_verified": rb_ok,
            "tom_val_surprise_auc": tom_auc,
            "tom_causal_leak_max": leak,
            "tom_distill_rows_consumed": int(tom.get("distill_rows_consumed") or 0),
            "flow_val_roc_auc": flow_auc,
            "flow_rlvr_rows_consumed": int(flow.get("rlvr_rows_consumed") or 0),
        },
    }


def _pillar17_reality_gap(p17: dict[str, Any]) -> dict[str, Any]:
    gaps: list[str] = []
    if not p17:
        return {"score": 0.0, "gaps": ["Missing Pillar 17 real-human vs Mel reality-gap calibrator report"], "metrics": {}}

    raw_score = float(p17.get("p17_reality_gap_score") or 0.0)
    ca = p17.get("critic_alignment") or {}
    sa = p17.get("spatial_alignment") or {}
    tau = float(ca.get("kendall_tau") or 0.0)
    rho = float(ca.get("spearman_rho") or 0.0)
    tier_ok = bool(ca.get("strict_tier_order_ok"))
    worlds_aligned = int(sa.get("worlds_aligned") or 0)

    score = raw_score
    if not tier_ok:
        score = min(score, 40.0)
        gaps.append("Critic Great > Good > Bad strict tier ordering failed")
    if worlds_aligned < 6:
        score = min(score, 45.0)
        gaps.append(f"Only {worlds_aligned}/8 worlds aligned against spatial_analytics.sqlite3")
    if tau < 0.40:
        score = min(score, 45.0)
        gaps.append(f"Low human-vs-Mel Kendall tau ({tau:.3f} < 0.40)")

    return {
        "score": _clamp100(score),
        "gaps": gaps,
        "metrics": {
            "kendall_tau": tau,
            "spearman_rho": rho,
            "critic_mae_0_10": float(ca.get("mae_0_10") or 0.0),
            "strict_tier_order_ok": tier_ok,
            "spatial_worlds_aligned": f"{worlds_aligned}/8",
            "spatial_mae_0_10": float(sa.get("spatial_mae_0_10") or 0.0),
        },
    }


def run_mel_humanbench_v2(
    paths: V2BenchPaths = V2BenchPaths(),
    out_dir: Path | None = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    v1 = run_mel_humanbench(paths=paths.v1_paths, out_dir=None)
    pillars: dict[str, dict[str, Any]] = dict(v1.get("pillars") or {})

    embodied = _read_json_safe(paths.p11_13_report)
    p14 = _read_json_safe(paths.p14_report)
    p15 = _read_json_safe(paths.p15_report)
    p16 = _read_json_safe(paths.p16_report)
    p17 = _read_json_safe(paths.p17_report)

    pillars["11_pixel_driven_motor_control"] = _pillar11_pixel_motor(embodied)
    pillars["12_blind_mode_zero_telemetry"] = _pillar12_blind_mode(embodied)
    pillars["13_temporal_motion_vision"] = _pillar13_temporal_motion(embodied)
    pillars["14_compositional_music_and_cultural_taste"] = _pillar14_compositional_music_cultural(p14)
    pillars["15_live_voice_and_social_chemistry"] = _pillar15_voice_social_chemistry(p15)
    pillars["16_guarded_online_weight_retraining"] = _pillar16_online_weight_retraining(p16)
    pillars["17_real_human_reality_gap_calibration"] = _pillar17_reality_gap(p17)

    scores = [float(p["score"]) for p in pillars.values()]
    composite = round(sum(scores) / len(scores), 1) if scores else 0.0
    passing_90 = sum(1 for s in scores if s >= 90.0)
    grade = (
        "INDISTINGUISHABLE HUMAN-AAA v2.0 (>=93)" if (composite >= 93.0 and passing_90 == len(pillars)) else (
            "HUMAN-GRADE AAA (>=90)" if composite >= 90.0 else (
                "STRONG BETA (75-89)" if composite >= 75.0 else "DEVELOPING (<75)"
            )
        )
    )

    ranked_gaps: list[dict[str, Any]] = []
    for pname, pdata in sorted(pillars.items(), key=lambda kv: kv[1]["score"]):
        for g in pdata.get("gaps") or []:
            ranked_gaps.append({"pillar": pname, "pillar_score": pdata["score"], "gap": g})

    report = {
        "ok": bool(composite >= 93.0 and passing_90 == len(pillars)),
        "schema": SCHEMA,
        "ts_utc": _utc_now(),
        "wave_audited": v1.get("wave_audited", 0),
        "v1_overall_0_100": v1.get("overall_humanbench_0_100", 0.0),
        "overall_humanbench_v2_0_100": composite,
        "grade": grade,
        "pillars_passing_90": passing_90,
        "pillars_total": len(pillars),
        "pillars": pillars,
        "prioritized_gaps": ranked_gaps,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        jtmp = out_dir / "latest_v2_report.json.tmp"
        jtmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        jtmp.replace(out_dir / "latest_v2_report.json")

        lines = [
            "# CereWorld MelHumanBench v2.0 — 17-Pillar Report",
            "",
            f"- **Generated:** {report['ts_utc']}",
            f"- **Latest Flywheel Wave Audited:** Wave {report['wave_audited']}",
            f"- **Overall MelHumanBench v2.0 Score:** **{composite} / 100** (`{grade}`)",
            f"- **Pillars >= 90/100:** `{passing_90} / {len(pillars)}`",
            "",
            "## 17-Pillar Scorecard",
            "",
            "| Pillar | Score | Status | Top Gap |",
            "|---|---:|---|---|",
        ]
        for pname, pdata in pillars.items():
            sc = pdata["score"]
            st = "HUMAN-AAA" if sc >= 90.0 else ("GOOD" if sc >= 75.0 else ("WEAK" if sc >= 50.0 else "BLINDSPOT"))
            g0 = (pdata.get("gaps") or ["None"])[0]
            lines.append(f"| `{pname}` | **{sc:.1f}** | {st} | {g0} |")
        lines.extend(["", "## Prioritized Gaps (Lowest Pillars First)", ""])
        if ranked_gaps:
            for i, item in enumerate(ranked_gaps, 1):
                lines.append(f"{i}. **[{item['pillar']} — {item['pillar_score']:.1f}]** {item['gap']}")
        else:
            lines.append("None — all 17 pillars clean!")
        mtmp = out_dir / "MEL_HUMANBENCH_V2_REPORT.md.tmp"
        mtmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        mtmp.replace(out_dir / "MEL_HUMANBENCH_V2_REPORT.md")

    return report


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mel_hb_v2_test_") as td:
        root = Path(td)
        # 1. Missing P11-P17 JSONs must score 0.0 (< 25)
        empty_v1 = BenchPaths(
            flywheel_dir=root / "fw",
            flywheel_db=root / "fw.sqlite3",
            mel20_db=root / "m20.sqlite3",
            autobio_db=root / "auto.sqlite3",
            bandit_db=root / "bandit.sqlite3",
            worldbench_exec=root / "wb.json",
            nas_taste_dir=root / "nas",
            trainloop_dir=root / "tl",
            flywheel_src=root / "fw.py",
        )
        missing_paths = V2BenchPaths(
            v1_paths=empty_v1,
            p11_13_report=root / "missing_emb.json",
            p14_report=root / "missing_p14.json",
            p15_report=root / "missing_p15.json",
            p16_report=root / "missing_p16.json",
            p17_report=root / "missing_p17.json",
        )
        rep_missing = run_mel_humanbench_v2(paths=missing_paths, out_dir=None)
        p11_17_keys = [
            "11_pixel_driven_motor_control",
            "12_blind_mode_zero_telemetry",
            "13_temporal_motion_vision",
            "14_compositional_music_and_cultural_taste",
            "15_live_voice_and_social_chemistry",
            "16_guarded_online_weight_retraining",
            "17_real_human_reality_gap_calibration",
        ]
        missing_all_low = all(rep_missing["pillars"][k]["score"] < 25.0 for k in p11_17_keys)

        # 2. Healthy synthetic P11-P17 JSONs must all score >= 95
        emb_file = root / "emb.json"
        emb_file.write_text(json.dumps({
            "mean_reaction_ms": 620.0,
            "mean_blind_clarity_0_10": 8.4,
            "mean_motion_smoothness_0_100": 92.0,
            "per_world": {
                f"w{i}": {
                    "p11_motor": {"ok": True, "steps_executed": 6, "mean_reaction_ms": 620.0},
                    "p12_blind": {"ok": True, "zero_telemetry_guaranteed": True, "blind_affordance_clarity_0_10": 8.4},
                    "p13_motion": {"ok": True, "frames_captured": 8, "motion_smoothness_0_100": 92.0},
                }
                for i in range(8)
            },
        }), encoding="utf-8")
        p14_file = root / "p14.json"
        p14_file.write_text(json.dumps({
            "overall_composition_score_0_10": 8.8,
            "overall_20min_fatigue_risk_0_100": 20.0,
            "youtube_catalog_total_items": 214,
            "youtube_domains_covered": list(REQUIRED_CULTURAL_DOMAINS),
        }), encoding="utf-8")
        p15_file = root / "p15.json"
        p15_file.write_text(json.dumps({
            "p15_social_chemistry_score": 99.0,
            "private_memory_isolation_ok": True,
            "robotic_phrase_count": 0,
            "total_turns_completed": 18,
            "polyglot_fidelity_pct": 100.0,
            "mean_latency_ms": 1400.0,
        }), encoding="utf-8")
        p16_file = root / "p16.json"
        p16_file.write_text(json.dumps({
            "p16_online_retrain_score": 100.0,
            "rollback_guard_verified": True,
            "human_tom_retrain": {"distill_rows_consumed": 550, "after_metrics": {"causal_leak_max": 0.0, "val_surprise_auc": 0.79}},
            "flow_fun_retrain": {"rlvr_rows_consumed": 200, "after_metrics": {"val_roc_auc": 1.0}},
        }), encoding="utf-8")
        p17_file = root / "p17.json"
        p17_file.write_text(json.dumps({
            "p17_reality_gap_score": 99.4,
            "critic_alignment": {"kendall_tau": 0.81, "spearman_rho": 0.91, "mae_0_10": 0.44, "strict_tier_order_ok": True},
            "spatial_alignment": {"worlds_aligned": 8, "spatial_mae_0_10": 0.58},
        }), encoding="utf-8")

        good_paths = V2BenchPaths(
            v1_paths=empty_v1,
            p11_13_report=emb_file,
            p14_report=p14_file,
            p15_report=p15_file,
            p16_report=p16_file,
            p17_report=p17_file,
        )
        rep_good = run_mel_humanbench_v2(paths=good_paths, out_dir=root / "out")
        rep_good2 = run_mel_humanbench_v2(paths=good_paths, out_dir=None)
        good_all_high = all(rep_good["pillars"][k]["score"] >= 95.0 for k in p11_17_keys)

        checks = {
            "total_pillars_is_17": rep_good["pillars_total"] == 17,
            "missing_p11_17_all_score_lt_25": missing_all_low,
            "healthy_p11_17_all_score_ge_95": good_all_high,
            "report_artifacts_written": (root / "out" / "latest_v2_report.json").is_file() and (root / "out" / "MEL_HUMANBENCH_V2_REPORT.md").is_file(),
            "deterministic_repeat": rep_good["overall_humanbench_v2_0_100"] == rep_good2["overall_humanbench_v2_0_100"],
        }
        wrong = sum(1 for v in checks.values() if not v)
        return {
            "schema": SCHEMA,
            "self_test_pass": wrong == 0,
            "WrongAcc": wrong,
            "good_p11_17_scores": {k: rep_good["pillars"][k]["score"] for k in p11_17_keys},
            "checks": checks,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld MelHumanBench v2.0 (17 Pillars)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1

    rep = run_mel_humanbench_v2()
    summary = {
        "ok": rep["ok"],
        "schema": rep["schema"],
        "wave_audited": rep["wave_audited"],
        "v1_overall_0_100": rep["v1_overall_0_100"],
        "overall_humanbench_v2_0_100": rep["overall_humanbench_v2_0_100"],
        "grade": rep["grade"],
        "pillars_passing_90": f"{rep['pillars_passing_90']}/{rep['pillars_total']}",
        "pillar_scores": {k: v["score"] for k, v in rep["pillars"].items()},
        "top_gaps": rep["prioritized_gaps"][:10],
        "report_md": str(DEFAULT_OUT_DIR / "MEL_HUMANBENCH_V2_REPORT.md"),
    }
    print(json.dumps(summary, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
