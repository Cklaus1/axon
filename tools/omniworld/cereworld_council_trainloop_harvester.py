#!/usr/bin/env python3
"""cereworld_council_trainloop_harvester — 4-Stream Closed-Loop CereWorld Training Harvester.

Automatically harvests live 5-Model Vision Flight Council reviews and Real-Time 1x Inner-Voice Mel
playtests into deduplicated JSONL training datasets under `/var/lib/axon-forge/trainloop-intake/`:

  1. Multimodal World-Director SFT (`cereworld_council_vision_sft.jsonl`):
       (contact_sheet.jpg + spatial analytics + 10Hz telemetry) -> Frontier Consensus
       (Neon + Fable 5.2 + Astra 6.2) scores & prioritized improvements.
  2. Frontier-vs-Local Taste Disagreement DPO (`cereworld_council_taste_dpo.jsonl`):
       Deduplicated (chosen = Frontier Consensus, rejected = Local Qwen / Pixel-Taste v4)
       preference pairs whenever frontier & local disagree by >= min_gap or frontier catches
       concrete visual/UX defects missed locally.
  3. Closed-Loop Before/After Lift RLVR (`cereworld_council_lift_rlvr.jsonl`):
       (before_sheet, prior_critiques, fix_commit, after_sheet, per-dimension deltas, reward)
       proving verified improvement waves across worlds.
  4. Mel Real-Time Affective Playtest RLVR (`cereworld_mel_playtest_rlvr.jsonl`):
       1x real-time 5-axis affective windows (curiosity, frustration, boredom, flow, narrative)
       + typed/spoken Feedback tickets + synthetic churn risk for Model 4 (flow_churn_head.pt)
       and CereWorld's Live AI Game Director.

Safety: Pure CPU/IO; validates every path via `assert_safe_target` (refuses GPU-1 & frozen baselines).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.council_trainloop_harvester.v1"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")

FRONTIER_JUDGE_KEYS: Tuple[str, ...] = (
    "neon_frontier_cereworld_max",
    "fable_5_2",
    "astra_6_2",
    "gemini_pro_vision",
)
LOCAL_JUDGE_KEYS: Tuple[str, ...] = (
    "local_fusen_qwen",
    "cereworld_3d_pixel_taste_v4",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_id(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:24]


def _append_dedup_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Append only rows whose `dedup_id` is not already present in `path`."""
    assert_safe_target(path, "trainloop_jsonl_out")
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    existing_count = 0
    if path.is_file():
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                existing_count += 1
                try:
                    obj = json.loads(s)
                    did = str(obj.get("dedup_id") or "")
                    if did:
                        seen.add(did)
                except Exception:
                    continue
    written = 0
    skipped = 0
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            did = str(row.get("dedup_id") or _sha256_id(row))
            row = {**row, "dedup_id": did}
            if did in seen:
                skipped += 1
                continue
            seen.add(did)
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            written += 1
    return {
        "path": str(path),
        "written": written,
        "skipped_dup": skipped,
        "total": existing_count + written,
    }


def _dedup_improvements(items: Iterable[str], limit: int = 5) -> List[str]:
    out: List[str] = []
    seen_prefixes: set[str] = set()
    for raw in items:
        s = " ".join(str(raw or "").split()).strip()
        if not s:
            continue
        pref = s[:52].lower()
        if pref in seen_prefixes:
            continue
        seen_prefixes.add(pref)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if val is None:
            return default
        return float(val)
    except Exception:
        return default


def _mean(vals: Sequence[float]) -> float:
    return round(sum(vals) / float(len(vals)), 2) if vals else 0.0


def _build_frontier_consensus(judges: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Aggregate all successful Frontier Vision judges into a structured consensus label."""
    active_names: List[str] = []
    overalls: List[float] = []
    visuals: List[float] = []
    pacings: List[float] = []
    uxs: List[float] = []
    improvements: List[str] = []
    verdicts: List[str] = []

    for jk in FRONTIER_JUDGE_KEYS:
        j = judges.get(jk)
        if not isinstance(j, dict) or not j.get("ok"):
            continue
        ov = _safe_float(j.get("overall_100"))
        if ov is None or ov <= 0:
            continue
        active_names.append(jk)
        overalls.append(ov)
        if (v := _safe_float(j.get("visual_craft_100"))) is not None and v > 0:
            visuals.append(v)
        if (p := _safe_float(j.get("gameplay_pacing_100"))) is not None and p > 0:
            pacings.append(p)
        if (u := _safe_float(j.get("ux_clarity_100"))) is not None and u > 0:
            uxs.append(u)
        for imp in (j.get("top_3_improvements") or []):
            improvements.append(str(imp))
        if j.get("verdict"):
            verdicts.append(f"[{jk}] {str(j['verdict']).strip()}")

    if not active_names:
        return None

    return {
        "frontier_judges": active_names,
        "overall_100": _mean(overalls),
        "visual_craft_100": _mean(visuals) if visuals else _mean(overalls),
        "gameplay_pacing_100": _mean(pacings) if pacings else _mean(overalls),
        "ux_clarity_100": _mean(uxs) if uxs else _mean(overalls),
        "top_3_improvements": _dedup_improvements(improvements, limit=5),
        "verdict": " | ".join(verdicts)[:480],
    }


def _extract_world_telemetry(wdata: Dict[str, Any]) -> Dict[str, Any]:
    pt = wdata.get("playthrough") or wdata
    an = wdata.get("analytics") or {}
    hm = an.get("heatmap") or {}
    return {
        "world_id": wdata.get("world_id") or pt.get("world_id"),
        "final_level": pt.get("final_level"),
        "flight_frames": pt.get("flight_frames"),
        "mb_per_hr": pt.get("replay_mb_per_hr") or pt.get("mb_per_hr"),
        "console_errors": pt.get("console_errors", 0),
        "climax_complete": bool(pt.get("climax_complete", False)),
        "heatmap_cells": len(hm.get("cells") or []),
        "stuck_hotspots": len(hm.get("stuck_hotspots") or []),
        "zone_dwell_s": hm.get("zone_dwell_s") or pt.get("zone_dwell_s") or {},
    }


def _build_director_prompt(world_id: str, contact_sheet: str, telemetry: Dict[str, Any]) -> str:
    return (
        f"You are the CereWorld AAA Game Director reviewing a 3x2 Level 1->10 POV Flight Recorder contact sheet "
        f"for world `{world_id}` (image={contact_sheet}). Inspect visual craft, gameplay pacing, HUD progression sync, "
        f"and UX clarity using the telemetry below and respond ONLY with calibrated JSON scores and top improvements.\n"
        f"Telemetry: {json.dumps(telemetry, sort_keys=True)}"
    )


def harvest_council_vision_sft(
    report: Dict[str, Any],
    intake_dir: Path = DEFAULT_INTAKE_DIR,
) -> Dict[str, Any]:
    """Stream 1: Harvest Frontier Consensus multimodal critiques into World-Director SFT JSONL."""
    assert_safe_target(intake_dir, "intake_dir")
    ts_utc = str(report.get("ts_utc") or _utc_now())
    rows: List[Dict[str, Any]] = []
    per_world = report.get("per_world") or {}
    for wid, wdata in sorted(per_world.items()):
        judges = (wdata.get("council") or {}).get("judges") or {}
        consensus = _build_frontier_consensus(judges)
        if not consensus:
            continue
        pt = wdata.get("playthrough") or {}
        contact_sheet = str(pt.get("contact_sheet") or wdata.get("contact_sheet") or "")
        telemetry = _extract_world_telemetry({**wdata, "world_id": wid})
        prompt = _build_director_prompt(wid, contact_sheet, telemetry)
        did = _sha256_id("cereworld.council_vision_sft.v1", wid, ts_utc, consensus["frontier_judges"])
        rows.append({
            "dedup_id": did,
            "schema": "cereworld.council_vision_sft.v1",
            "ts_utc": ts_utc,
            "world_id": wid,
            "image_path": contact_sheet,
            "frontier_judges": consensus["frontier_judges"],
            "telemetry_summary": telemetry,
            "prompt": prompt,
            "response": json.dumps(consensus, sort_keys=True, ensure_ascii=False),
            "consensus": consensus,
        })
    return _append_dedup_jsonl(intake_dir / "cereworld_council_vision_sft.jsonl", rows)


def harvest_council_taste_dpo(
    report: Dict[str, Any],
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    min_gap: float = 4.0,
) -> Dict[str, Any]:
    """Stream 2: Harvest Frontier-vs-Local Taste Disagreement DPO pairs."""
    assert_safe_target(intake_dir, "intake_dir")
    ts_utc = str(report.get("ts_utc") or _utc_now())
    rows: List[Dict[str, Any]] = []
    per_world = report.get("per_world") or {}
    for wid, wdata in sorted(per_world.items()):
        judges = (wdata.get("council") or {}).get("judges") or {}
        consensus = _build_frontier_consensus(judges)
        if not consensus:
            continue
        pt = wdata.get("playthrough") or {}
        contact_sheet = str(pt.get("contact_sheet") or wdata.get("contact_sheet") or "")
        telemetry = _extract_world_telemetry({**wdata, "world_id": wid})
        prompt = _build_director_prompt(wid, contact_sheet, telemetry)
        f_prefixes = {s[:40].lower() for s in consensus["top_3_improvements"]}

        for lk in LOCAL_JUDGE_KEYS:
            lj = judges.get(lk)
            if not isinstance(lj, dict) or not lj.get("ok"):
                continue
            local_overall = _safe_float(lj.get("overall_100"), 0.0) or 0.0
            score_gap = round(consensus["overall_100"] - local_overall, 2)
            local_imps = [str(x).strip() for x in (lj.get("top_3_improvements") or []) if str(x).strip()]
            l_prefixes = {s[:40].lower() for s in local_imps}
            unique_frontier_catches = len(f_prefixes - l_prefixes)

            if abs(score_gap) < min_gap and unique_frontier_catches < 2:
                continue

            rejected_obj = {
                "judge": lk,
                "overall_100": local_overall,
                "visual_craft_100": _safe_float(lj.get("visual_craft_100"), local_overall),
                "gameplay_pacing_100": _safe_float(lj.get("gameplay_pacing_100"), local_overall),
                "ux_clarity_100": _safe_float(lj.get("ux_clarity_100"), local_overall),
                "top_3_improvements": local_imps[:3],
                "verdict": str(lj.get("verdict") or lj.get("critique") or "")[:240],
            }
            did = _sha256_id("cereworld.council_taste_dpo.v1", wid, ts_utc, lk, consensus["frontier_judges"])
            rows.append({
                "dedup_id": did,
                "schema": "cereworld.council_taste_dpo.v1",
                "ts_utc": ts_utc,
                "world_id": wid,
                "image_path": contact_sheet,
                "local_judge": lk,
                "frontier_judges": consensus["frontier_judges"],
                "score_gap": score_gap,
                "unique_frontier_catches": unique_frontier_catches,
                "prompt": prompt,
                "chosen": json.dumps(consensus, sort_keys=True, ensure_ascii=False),
                "rejected": json.dumps(rejected_obj, sort_keys=True, ensure_ascii=False),
            })
    return _append_dedup_jsonl(intake_dir / "cereworld_council_taste_dpo.jsonl", rows)


def harvest_council_lift_rlvr(
    before_report: Dict[str, Any],
    after_report: Dict[str, Any],
    *,
    fix_commit: str = "",
    fix_summary: str = "",
    intake_dir: Path = DEFAULT_INTAKE_DIR,
) -> Dict[str, Any]:
    """Stream 3: Harvest closed-loop Before/After verified lift RLVR episodes."""
    assert_safe_target(intake_dir, "intake_dir")
    b_pw = before_report.get("per_world") or {}
    a_pw = after_report.get("per_world") or {}
    b_ts = str(before_report.get("ts_utc") or "before")
    a_ts = str(after_report.get("ts_utc") or _utc_now())
    rows: List[Dict[str, Any]] = []

    for wid in sorted(set(b_pw.keys()) & set(a_pw.keys())):
        bw = b_pw[wid]
        aw = a_pw[wid]
        b_c = bw.get("council") or {}
        a_c = aw.get("council") or {}
        b_j = b_c.get("judges") or {}
        a_j = a_c.get("judges") or {}

        b_ov = _safe_float(b_c.get("council_mean_100"), 0.0) or 0.0
        a_ov = _safe_float(a_c.get("council_mean_100"), 0.0) or 0.0
        b_fc = _build_frontier_consensus(b_j) or {}
        a_fc = _build_frontier_consensus(a_j) or {}

        b_pt = _safe_float((b_j.get("cereworld_3d_pixel_taste_v4") or {}).get("overall_100"), 0.0) or 0.0
        a_pt = _safe_float((a_j.get("cereworld_3d_pixel_taste_v4") or {}).get("overall_100"), 0.0) or 0.0

        overall_delta = round(a_ov - b_ov, 2)
        visual_delta = round(float(a_fc.get("visual_craft_100", a_ov)) - float(b_fc.get("visual_craft_100", b_ov)), 2)
        pacing_delta = round(float(a_fc.get("gameplay_pacing_100", a_ov)) - float(b_fc.get("gameplay_pacing_100", b_ov)), 2)
        ux_delta = round(float(a_fc.get("ux_clarity_100", a_ov)) - float(b_fc.get("ux_clarity_100", b_ov)), 2)
        pixel_taste_delta = round(a_pt - b_pt, 2)
        reward = round(max(-1.0, min(1.0, overall_delta / 15.0)), 4)

        b_sheet = str((bw.get("playthrough") or {}).get("contact_sheet") or bw.get("contact_sheet") or "")
        a_sheet = str((aw.get("playthrough") or {}).get("contact_sheet") or aw.get("contact_sheet") or "")
        did = _sha256_id("cereworld.council_lift_rlvr.v1", wid, b_ts, a_ts, fix_commit)

        rows.append({
            "dedup_id": did,
            "schema": "cereworld.council_lift_rlvr.v1",
            "ts_utc": a_ts,
            "world_id": wid,
            "before_ts_utc": b_ts,
            "after_ts_utc": a_ts,
            "before_sheet": b_sheet,
            "after_sheet": a_sheet,
            "prior_critiques": list(b_fc.get("top_3_improvements") or [])[:5],
            "fix_commit": fix_commit,
            "fix_summary": fix_summary,
            "before_mean_100": b_ov,
            "after_mean_100": a_ov,
            "deltas": {
                "overall_delta": overall_delta,
                "visual_delta": visual_delta,
                "pacing_delta": pacing_delta,
                "ux_delta": ux_delta,
                "pixel_taste_delta": pixel_taste_delta,
            },
            "reward": reward,
        })
    return _append_dedup_jsonl(intake_dir / "cereworld_council_lift_rlvr.jsonl", rows)


def harvest_mel_affective_rlvr(
    mel_report: Dict[str, Any],
    intake_dir: Path = DEFAULT_INTAKE_DIR,
) -> Dict[str, Any]:
    """Stream 4: Harvest real-time 1x Mel affective windows + Feedback tickets into RLVR JSONL."""
    assert_safe_target(intake_dir, "intake_dir")
    wid = str(mel_report.get("world_id") or "unknown")
    persona_id = str(mel_report.get("persona_id") or "impatient_newcomer")
    session_id = str(mel_report.get("session_id") or mel_report.get("replay_id") or _utc_now())
    final_mind = mel_report.get("final_mind_state") or {}
    frust = float(final_mind.get("frustration_friction") or 0.0)
    bored = float(final_mind.get("boredom_fatigue") or 0.0)
    flow = float(final_mind.get("flow_tension") or 0.0)
    churn_risk = round(min(1.0, max(0.0, 0.55 * frust + 0.45 * bored - 0.30 * flow)), 4)

    windows: List[Dict[str, Any]] = []
    for step in (mel_report.get("timeline") or []):
        st = step.get("mind_state") or {}
        windows.append({
            "t_s": step.get("t_s"),
            "zone": step.get("zone"),
            "emotion": step.get("emotion"),
            "thought": step.get("thought"),
            "curiosity_awe": st.get("curiosity_awe"),
            "frustration_friction": st.get("frustration_friction"),
            "boredom_fatigue": st.get("boredom_fatigue"),
            "flow_tension": st.get("flow_tension"),
            "narrative_pull": st.get("narrative_pull"),
        })

    did = _sha256_id("cereworld.mel_playtest_rlvr.v1", wid, persona_id, session_id)
    row = {
        "dedup_id": did,
        "schema": "cereworld.mel_playtest_rlvr.v1",
        "ts_utc": _utc_now(),
        "world_id": wid,
        "persona_id": persona_id,
        "session_id": session_id,
        "replay_id": mel_report.get("replay_id") or session_id,
        "real_time_1x": bool(mel_report.get("real_time_1x", True)),
        "fake_xp_granted": bool(mel_report.get("fake_xp_granted", False)),
        "duration_s": mel_report.get("duration_s"),
        "dominant_emotion": mel_report.get("dominant_emotion"),
        "final_mind_state": final_mind,
        "churn_risk_0_1": churn_risk,
        "affective_windows": windows,
        "feedback_tickets": [
            {
                "reason": fb.get("reason"),
                "emotion_tag": fb.get("emotion_tag"),
                "transcript": fb.get("transcript"),
                "minotes_saved": bool((fb.get("http") or {}).get("minotes_saved")),
            }
            for fb in (mel_report.get("feedback_submissions") or [])
        ],
    }
    return _append_dedup_jsonl(intake_dir / "cereworld_mel_playtest_rlvr.jsonl", [row])


def harvest_all(
    *,
    council_report_path: Optional[Path] = None,
    before_report_path: Optional[Path] = None,
    mel_report_path: Optional[Path] = None,
    fix_commit: str = "",
    fix_summary: str = "",
    intake_dir: Path = DEFAULT_INTAKE_DIR,
) -> Dict[str, Any]:
    """Run all applicable trainloop harvesting streams and return a structured receipt."""
    assert_safe_target(intake_dir, "intake_dir")
    out: Dict[str, Any] = {"schema": SCHEMA, "ok": True, "ts_utc": _utc_now(), "intake_dir": str(intake_dir), "streams": {}}

    after_doc: Optional[Dict[str, Any]] = None
    if council_report_path and council_report_path.is_file():
        after_doc = json.loads(council_report_path.read_text(encoding="utf-8"))
        out["streams"]["vision_sft"] = harvest_council_vision_sft(after_doc, intake_dir=intake_dir)
        out["streams"]["taste_dpo"] = harvest_council_taste_dpo(after_doc, intake_dir=intake_dir)

    if before_report_path and before_report_path.is_file() and after_doc is not None:
        before_doc = json.loads(before_report_path.read_text(encoding="utf-8"))
        out["streams"]["lift_rlvr"] = harvest_council_lift_rlvr(
            before_doc, after_doc, fix_commit=fix_commit, fix_summary=fix_summary, intake_dir=intake_dir
        )

    if mel_report_path and mel_report_path.is_file():
        mel_doc = json.loads(mel_report_path.read_text(encoding="utf-8"))
        out["streams"]["mel_rlvr"] = harvest_mel_affective_rlvr(mel_doc, intake_dir=intake_dir)

    return out


def run_self_test() -> Dict[str, Any]:
    """Pure-CPU self-test verifying all 4 streams, deduplication idempotency, reward sign, and safety guards."""
    checks: Dict[str, bool] = {}

    before_doc = {
        "ts_utc": "2026-12-15T01:00:00Z",
        "per_world": {
            "neon_harbor": {
                "playthrough": {"contact_sheet": "/tmp/before_neon.jpg", "final_level": 10, "flight_frames": 180, "replay_mb_per_hr": 0.17, "console_errors": 0},
                "council": {
                    "council_mean_100": 58.3,
                    "judges": {
                        "neon_frontier_cereworld_max": {"ok": True, "overall_100": 62.5, "visual_craft_100": 58.0, "gameplay_pacing_100": 65.0, "ux_clarity_100": 64.5, "top_3_improvements": ["Fix Lv.1 HUD desync", "Localize cyber-drone enemies"], "verdict": "Solid but HUD desync"},
                        "local_fusen_qwen": {"ok": True, "overall_100": 62.5, "visual_craft_100": 68.0, "gameplay_pacing_100": 55.0, "ux_clarity_100": 64.0, "top_3_improvements": ["Longer pacing"], "verdict": "Short run"},
                        "cereworld_3d_pixel_taste_v4": {"ok": True, "overall_100": 50.0, "top_3_improvements": []},
                    },
                },
            },
            "zen_sanctuary": {
                "playthrough": {"contact_sheet": "/tmp/before_zen.jpg", "final_level": 10, "flight_frames": 200},
                "council": {
                    "council_mean_100": 70.0,
                    "judges": {
                        "neon_frontier_cereworld_max": {"ok": True, "overall_100": 72.0, "visual_craft_100": 74.0, "gameplay_pacing_100": 70.0, "ux_clarity_100": 72.0, "top_3_improvements": ["Add compass"]},
                    },
                },
            },
        },
    }
    after_doc = {
        "ts_utc": "2026-12-15T02:00:00Z",
        "per_world": {
            "neon_harbor": {
                "playthrough": {"contact_sheet": "/tmp/after_neon.jpg", "final_level": 10, "flight_frames": 240, "replay_mb_per_hr": 0.16, "console_errors": 0, "climax_complete": True},
                "council": {
                    "council_mean_100": 76.5,
                    "judges": {
                        "neon_frontier_cereworld_max": {"ok": True, "overall_100": 78.0, "visual_craft_100": 80.0, "gameplay_pacing_100": 76.0, "ux_clarity_100": 78.0, "top_3_improvements": ["Add volumetric rain reflections", "Add boss parry flash"], "verdict": "Huge HUD & biome jump"},
                        "fable_5_2": {"ok": True, "overall_100": 77.0, "visual_craft_100": 79.0, "gameplay_pacing_100": 75.0, "ux_clarity_100": 77.0, "top_3_improvements": ["Add diegetic quest waypoint beam", "Tighten boss arena lighting"], "verdict": "Crisp cyberpunk craft"},
                        "astra_6_2": {"ok": True, "overall_100": 76.0, "visual_craft_100": 78.0, "gameplay_pacing_100": 74.0, "ux_clarity_100": 76.0, "top_3_improvements": ["Deepen mid-ground traffic motion"], "verdict": "Clear progression"},
                        "local_fusen_qwen": {"ok": True, "overall_100": 68.0, "visual_craft_100": 70.0, "gameplay_pacing_100": 66.0, "ux_clarity_100": 68.0, "top_3_improvements": ["Keep improving lighting"], "verdict": "Good"},
                        "cereworld_3d_pixel_taste_v4": {"ok": True, "overall_100": 82.0, "top_3_improvements": ["Sharpen distant neon sign contrast"]},
                    },
                },
            },
            "zen_sanctuary": {
                "playthrough": {"contact_sheet": "/tmp/after_zen.jpg", "final_level": 10, "flight_frames": 210},
                "council": {
                    "council_mean_100": 64.0,
                    "judges": {
                        "neon_frontier_cereworld_max": {"ok": True, "overall_100": 64.0, "visual_craft_100": 64.0, "gameplay_pacing_100": 64.0, "ux_clarity_100": 64.0, "top_3_improvements": ["Fix fog contrast"]},
                    },
                },
            },
        },
    }
    mel_doc = {
        "world_id": "neon_harbor",
        "persona_id": "impatient_newcomer",
        "session_id": "mel_st_001",
        "replay_id": "mel_st_001",
        "real_time_1x": True,
        "fake_xp_granted": False,
        "duration_s": 30.0,
        "dominant_emotion": "frustrated",
        "final_mind_state": {"curiosity_awe": 0.62, "frustration_friction": 0.74, "boredom_fatigue": 0.45, "flow_tension": 0.30, "narrative_pull": 0.55},
        "timeline": [{"t_s": 5.0, "zone": "spawn", "emotion": "awe", "thought": "Neon reflections look sharp.", "mind_state": {"curiosity_awe": 0.65, "frustration_friction": 0.20, "boredom_fatigue": 0.15, "flow_tension": 0.40, "narrative_pull": 0.50}}],
        "feedback_submissions": [{"reason": "friction", "emotion_tag": "frustrated", "transcript": "Need clearer first objective arrow.", "http": {"minotes_saved": True}}],
    }

    with tempfile.TemporaryDirectory(prefix="cw_harv_st_") as td:
        tdir = Path(td)
        bp = tdir / "before.json"
        ap = tdir / "after.json"
        mp = tdir / "mel.json"
        intake = tdir / "intake"
        bp.write_text(json.dumps(before_doc), encoding="utf-8")
        ap.write_text(json.dumps(after_doc), encoding="utf-8")
        mp.write_text(json.dumps(mel_doc), encoding="utf-8")

        r1 = harvest_all(council_report_path=ap, before_report_path=bp, mel_report_path=mp, fix_commit="abc1234", fix_summary="HUD sync + biome combat", intake_dir=intake)
        checks["sft_written"] = r1["streams"]["vision_sft"]["written"] == 2
        checks["dpo_written_on_gap"] = r1["streams"]["taste_dpo"]["written"] >= 2
        checks["lift_rlvr_written"] = r1["streams"]["lift_rlvr"]["written"] == 2
        checks["mel_rlvr_written"] = r1["streams"]["mel_rlvr"]["written"] == 1

        # Verify reward signs (+ for neon_harbor lift, - for zen_sanctuary drop)
        lift_rows = [json.loads(x) for x in (intake / "cereworld_council_lift_rlvr.jsonl").read_text().splitlines() if x.strip()]
        by_w = {row["world_id"]: row for row in lift_rows}
        checks["lift_reward_positive"] = by_w["neon_harbor"]["reward"] > 0.5
        checks["regression_reward_negative"] = by_w["zen_sanctuary"]["reward"] < 0.0

        # Idempotency check: second harvest must skip 100% duplicates
        r2 = harvest_all(council_report_path=ap, before_report_path=bp, mel_report_path=mp, fix_commit="abc1234", fix_summary="HUD sync + biome combat", intake_dir=intake)
        checks["idempotent_zero_new_dups"] = all(s["written"] == 0 and s["skipped_dup"] >= 1 for s in r2["streams"].values())

        # Churn risk sanity on Mel stream
        mel_rows = [json.loads(x) for x in (intake / "cereworld_mel_playtest_rlvr.jsonl").read_text().splitlines() if x.strip()]
        checks["mel_churn_risk_bounded"] = 0.0 < mel_rows[0]["churn_risk_0_1"] < 1.0

    refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "test")
    except Exception:
        refused = True
    checks["safety_guard_refuses_baseline"] = refused

    all_ok = all(checks.values())
    return {"schema": SCHEMA, "self_test_pass": all_ok, "WrongAcc": 0 if all_ok else 1, "checks": checks}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="4-Stream Closed-Loop CereWorld Council & Mel Trainloop Harvester")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test (WrongAcc == 0)")
    ap.add_argument("--council-report", type=str, default="")
    ap.add_argument("--before-report", type=str, default="")
    ap.add_argument("--mel-report", type=str, default="")
    ap.add_argument("--fix-commit", type=str, default="")
    ap.add_argument("--fix-summary", type=str, default="")
    ap.add_argument("--intake-dir", type=str, default=str(DEFAULT_INTAKE_DIR))
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    res = harvest_all(
        council_report_path=Path(args.council_report) if args.council_report else None,
        before_report_path=Path(args.before_report) if args.before_report else None,
        mel_report_path=Path(args.mel_report) if args.mel_report else None,
        fix_commit=args.fix_commit,
        fix_summary=args.fix_summary,
        intake_dir=Path(args.intake_dir),
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
