#!/usr/bin/env python3
"""CereWorlds — Mel Closed-Loop Learning & Calibration Pipelines (Loops 1-5).

Closes all 5 compounding feedback loops for Mel, Human-ToM, Council, Flow Director,
Growth Bandit, and Human-vs-Mel reality calibration (strictly CPU / GPU-0 via :18496):
  1. VLM + Real-Human -> `human_tom_mind_core.pt` Online Distillation
  2. 10-Min Council Digests -> Vision SFT / Taste DPO / Lift RLVR Auto-Harvest
  3. Mel Playtest & Rebirth Surveys -> Model #4 (`flow_fun_churn_head.pt`) & Flow Director Priors
  4. Mel Multimodal Trailer & Card Watch -> 320-Arm Growth Bandit Warm-Start Priors
  5. Real-Human vs. Mel Reality-Gap Calibrator (`spatial_analytics.sqlite3` vs `cereworld_20mel_flywheel.sqlite3`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.mel_closed_loops.v1"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TOM_DISTILL_PATH = DEFAULT_INTAKE_DIR / "cereworld_human_tom_online_distill.jsonl"
DEFAULT_RLVR_PATH = DEFAULT_INTAKE_DIR / "cereworld_mel_playtest_rlvr.jsonl"
DEFAULT_FLYWHEEL_DB = Path("/var/lib/axon-forge/telemetry/cereworld_20mel_flywheel.sqlite3")
DEFAULT_HUMAN_DB = Path("/var/lib/axon-forge/analytics/spatial_analytics.sqlite3")
DEFAULT_ANALYTICS_DIR = Path("/var/lib/axon-forge/analytics/mel_20_flywheel")
DEFAULT_FLOW_PRIORS_PATH = DEFAULT_ANALYTICS_DIR / "cereworld_flow_director_priors.json"
DEFAULT_REALITY_GAP_PATH = DEFAULT_ANALYTICS_DIR / "human_vs_mel_calibration_report.json"
DEFAULT_GROWTH_MANIFEST = Path("/var/lib/axon-forge/media/growth_marketing_kit/growth_kit_manifest.json")
DEFAULT_THUMB_MANIFEST = Path("/var/lib/axon-forge/media/thumb_experiments/thumb_experiments_manifest.json")
DEFAULT_BANDIT_PRIORS_PATH = Path("/var/lib/axon-forge/media/thumb_experiments/mel_bandit_warmstart_priors.json")
DEFAULT_ROUTER_URL = "http://127.0.0.1:18496"
DEFAULT_RETRAIN_STATE_PATH = DEFAULT_ANALYTICS_DIR / "auto_retrain_state.json"
DEFAULT_LORA_TRIGGER_PATH = DEFAULT_ANALYTICS_DIR / "pixel_taste_lora_v5_retrain_trigger.json"

_EMOTION_TARGET_SURPRISE: Dict[str, float] = {
    "frustrated": 0.85,
    "bored": 0.72,
    "awe": 0.60,
    "curious": 0.50,
    "flow": 0.20,
    "neutral": 0.15,
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_existing_keys(jsonl_path: Path, key_field: str = "dedupe_key") -> set[str]:
    keys: set[str] = set()
    if not jsonl_path.is_file():
        return keys
    try:
        for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            k = str(obj.get(key_field) or obj.get("digest_id") or "")
            if k:
                keys.add(k)
    except Exception:
        pass
    return keys


def _append_jsonl_dedup(jsonl_path: Path, row: Dict[str, Any], dedupe_key: str) -> bool:
    safe_path = Path(assert_safe_target(jsonl_path))
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_keys(safe_path)
    if dedupe_key and dedupe_key in existing:
        return False
    rec = dict(row)
    rec["dedupe_key"] = dedupe_key
    with safe_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    return True


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    safe_path = Path(assert_safe_target(path))
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe_path.with_suffix(safe_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    tmp.replace(safe_path)


# ---------------------------------------------------------------------------
# Loop 1 — VLM + Real-Human -> human_tom_mind_core.pt Online Distillation
# ---------------------------------------------------------------------------

def emit_tom_online_distill(
    obs_window: Sequence[Sequence[float]],
    mel_id: str,
    persona_id: str,
    world_id: str,
    tom_gut: Dict[str, Any],
    vlm_emotion: str,
    vlm_thought: str,
    *,
    source: str = "mel_vlm",
    out_path: Path = DEFAULT_TOM_DISTILL_PATH,
) -> Dict[str, Any]:
    """Emit a ToM distillation sample when VLM/human emotion diverges from ToM prediction."""
    safe_out = Path(assert_safe_target(out_path))
    emo = str(vlm_emotion or "neutral").strip().lower()
    target_surprise = float(_EMOTION_TARGET_SURPRISE.get(emo, 0.25))
    tom_surprise = float((tom_gut or {}).get("tom_surprise_shift", 0.5))
    divergence = abs(target_surprise - tom_surprise)
    should_emit = (divergence > 0.30) or (emo in ("frustrated", "bored") and tom_surprise < 0.35)
    if not should_emit:
        return {"ok": True, "emitted": False, "divergence": round(divergence, 4)}

    clean_window: List[List[float]] = []
    for row in list(obs_window)[-16:]:
        vals = [round(float(v), 5) for v in row[:10]]
        if len(vals) < 10:
            vals.extend([0.0] * (10 - len(vals)))
        clean_window.append(vals)
    if not clean_window:
        clean_window = [[0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.2, 0.2, 0.5]]

    sig = hashlib.sha256(
        f"{mel_id}|{world_id}|{emo}|{round(tom_surprise, 2)}|{str(vlm_thought)[:120]}".encode("utf-8")
    ).hexdigest()[:16]
    dedupe_key = f"tom_distill_{sig}"
    emitted = _append_jsonl_dedup(
        safe_out,
        {
            "schema": "cereworld.human_tom_online_distill.v1",
            "ts_utc": _now_utc(),
            "source": source,
            "mel_id": str(mel_id),
            "persona_id": str(persona_id),
            "world_id": str(world_id),
            "vlm_emotion": emo,
            "vlm_thought": str(vlm_thought)[:300],
            "tom_surprise": round(tom_surprise, 4),
            "target_surprise": round(target_surprise, 4),
            "divergence": round(divergence, 4),
            "inferred_archetype": str((tom_gut or {}).get("inferred_archetype") or "unknown"),
            "obs_window": clean_window,
        },
        dedupe_key=dedupe_key,
    )
    return {
        "ok": True,
        "emitted": emitted,
        "deduped": not emitted,
        "divergence": round(divergence, 4),
        "path": str(safe_out),
    }


def retrain_human_tom_from_distill(
    distill_path: Path = DEFAULT_TOM_DISTILL_PATH,
    *,
    max_steps: int = 30,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Safely fine-tune human_tom_mind_core.pt on distilled VLM/human windows with causal-leak guard."""
    safe_path = Path(assert_safe_target(distill_path))
    rows: List[Dict[str, Any]] = []
    if safe_path.is_file():
        for line in safe_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj.get("obs_window"), list) and obj["obs_window"]:
                    rows.append(obj)
            except Exception:
                continue
    if dry_run or len(rows) < 8:
        return {
            "ok": True,
            "skipped": True,
            "reason": "dry_run" if dry_run else "insufficient_distill_rows",
            "distill_rows": len(rows),
            "min_required": 8,
        }

    try:
        import torch
        import torch.nn.functional as F
        from cereworld_human_tom_mind_core import DEFAULT_CKPT, _load_checkpoint
    except Exception as exc:
        return {"ok": False, "skipped": True, "error": f"tom_imports_unavailable: {exc}"}

    model, meta = _load_checkpoint(DEFAULT_CKPT, device="cpu")
    if meta is None:
        return {"ok": False, "skipped": True, "error": "checkpoint_missing"}

    # Pad distilled windows to T=16 for batched CPU fine-tuning
    xs: List[List[List[float]]] = []
    ys: List[float] = []
    for r in rows[-256:]:
        w = [list(map(float, step[:10])) for step in r["obs_window"][-16:]]
        while len(w) < 16:
            w.insert(0, w[0])
        xs.append(w)
        ys.append(float(r.get("target_surprise", 0.5)))

    x_t = torch.tensor(xs, dtype=torch.float32)
    y_t = torch.tensor(ys, dtype=torch.float32).unsqueeze(-1)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    final_loss = 0.0
    for _ in range(max(1, min(int(max_steps), 60))):
        opt.zero_grad()
        out = model(x_t)
        pred = out["surprise_prob"][:, -1, :]
        loss = F.binary_cross_entropy(pred.clamp(1e-5, 1.0 - 1e-5), y_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())

    model.eval()
    # Hard causal-leak guard: perturbing future steps t>=10 must produce 0.0 change at t<10
    with torch.no_grad():
        probe = x_t[: min(16, len(x_t))]
        probe_future = probe.clone()
        probe_future[:, 10:, :] += 17.0
        o1 = model(probe)["surprise_prob"][:, :10, :]
        o2 = model(probe_future)["surprise_prob"][:, :10, :]
        causal_leak = float((o1 - o2).abs().max().item())
    if causal_leak > 1e-5:
        return {"ok": False, "saved": False, "error": "causal_leak_guard_failed", "causal_leak_max": causal_leak}

    new_meta = dict(meta)
    new_meta["state_dict"] = model.state_dict()
    new_meta["online_distill_rows"] = len(rows)
    new_meta["online_distill_loss"] = round(final_loss, 5)
    new_meta["online_distill_ts"] = _now_utc()
    tmp_ckpt = DEFAULT_CKPT.with_suffix(".pt.tmp")
    torch.save(new_meta, tmp_ckpt)
    tmp_ckpt.replace(DEFAULT_CKPT)
    return {
        "ok": True,
        "saved": True,
        "distill_rows": len(rows),
        "final_loss": round(final_loss, 5),
        "causal_leak_max": causal_leak,
    }


# ---------------------------------------------------------------------------
# Loop 2 — 10-Min Council Digests -> Vision SFT / Taste DPO / Lift RLVR
# ---------------------------------------------------------------------------

def harvest_council_digest_training(
    digest: Dict[str, Any],
    council_report: Dict[str, Any],
    *,
    prev_digest: Optional[Dict[str, Any]] = None,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
) -> Dict[str, Any]:
    """Emit Vision SFT, judge-disagreement Taste DPO, and before/after Lift RLVR rows."""
    safe_dir = Path(assert_safe_target(intake_dir))
    safe_dir.mkdir(parents=True, exist_ok=True)
    digest_id = str(digest.get("digest_id") or f"cycle_{digest.get('cycle_num', 0)}")
    sheet_path = str(council_report.get("contact_sheet_path") or digest.get("contact_sheet") or "")
    judges = [j for j in (council_report.get("judges") or []) if isinstance(j, dict)]
    ok_judges = [j for j in judges if j.get("ok") and j.get("score_0_10") is not None]

    sft_added = 0
    dpo_added = 0
    rlvr_added = 0

    if ok_judges:
        consensus_score = round(sum(float(j["score_0_10"]) for j in ok_judges) / len(ok_judges), 3)
        sft_row = {
            "schema": "cereworld.council_vision_sft.v1",
            "ts_utc": _now_utc(),
            "digest_id": digest_id,
            "cycle_num": digest.get("cycle_num"),
            "contact_sheet": sheet_path,
            "avg_council_score": consensus_score,
            "p0_count": int(digest.get("p0_count", 0)),
            "p1_count": int(digest.get("p1_count", 0)),
            "judges": [
                {"slot": j.get("slot"), "score_0_10": j.get("score_0_10"), "verdict": str(j.get("verdict") or "")[:600]}
                for j in ok_judges
            ],
        }
        if _append_jsonl_dedup(safe_dir / "cereworld_council_vision_sft.jsonl", sft_row, f"sft_{digest_id}"):
            sft_added = 1

    # Judge disagreement DPO pair (fusen-local vs pixel-taste-v4)
    if len(ok_judges) >= 2:
        j_sorted = sorted(ok_judges, key=lambda x: len(str(x.get("verdict") or "")), reverse=True)
        j1, j2 = j_sorted[0], j_sorted[1]
        s1, s2 = float(j1["score_0_10"]), float(j2["score_0_10"])
        if abs(s1 - s2) >= 1.0:
            dpo_row = {
                "schema": "cereworld.council_taste_dpo.v1",
                "ts_utc": _now_utc(),
                "digest_id": digest_id,
                "contact_sheet": sheet_path,
                "score_gap": round(abs(s1 - s2), 3),
                "chosen_judge": str(j1.get("slot")),
                "chosen_score": s1,
                "chosen": str(j1.get("verdict") or "")[:800],
                "rejected_judge": str(j2.get("slot")),
                "rejected_score": s2,
                "rejected": str(j2.get("verdict") or "")[:800],
            }
            if _append_jsonl_dedup(safe_dir / "cereworld_council_taste_dpo.jsonl", dpo_row, f"dpo_{digest_id}"):
                dpo_added = 1

    # Before/after Lift RLVR when council score or average survey fun improves
    if isinstance(prev_digest, dict):
        cur_score = digest.get("avg_council_score")
        prev_score = prev_digest.get("avg_council_score")
        score_delta = (
            round(float(cur_score) - float(prev_score), 3)
            if (cur_score is not None and prev_score is not None)
            else 0.0
        )
        cur_surveys = digest.get("rebirth_surveys") or []
        prev_surveys = prev_digest.get("rebirth_surveys") or []
        cur_fun = sum(float(s.get("fun_score", 0)) for s in cur_surveys) / max(1, len(cur_surveys)) if cur_surveys else 0.0
        prev_fun = sum(float(s.get("fun_score", 0)) for s in prev_surveys) / max(1, len(prev_surveys)) if prev_surveys else 0.0
        fun_delta = round(cur_fun - prev_fun, 3)
        if score_delta > 0.0 or fun_delta > 0.05:
            lift_row = {
                "schema": "cereworld.council_lift_rlvr.v1",
                "ts_utc": _now_utc(),
                "digest_id": digest_id,
                "prev_digest_id": str(prev_digest.get("digest_id") or ""),
                "score_delta": score_delta,
                "fun_delta": fun_delta,
                "after_score": cur_score,
                "before_score": prev_score,
                "contact_sheet": sheet_path,
            }
            if _append_jsonl_dedup(safe_dir / "cereworld_council_lift_rlvr.jsonl", lift_row, f"lift_{digest_id}"):
                rlvr_added = 1

    return {"ok": True, "sft_added": sft_added, "dpo_added": dpo_added, "rlvr_added": rlvr_added}


# ---------------------------------------------------------------------------
# Loop 3 — Mel Playtest & Rebirth Surveys -> Model #4 & Live Game Director
# ---------------------------------------------------------------------------

def sync_playtest_to_flow_director(
    rlvr_path: Path = DEFAULT_RLVR_PATH,
    flywheel_db: Path = DEFAULT_FLYWHEEL_DB,
    out_path: Path = DEFAULT_FLOW_PRIORS_PATH,
) -> Dict[str, Any]:
    """Aggregate playtest RLVR + rebirth surveys into Live Game Director intervention priors."""
    safe_rlvr = Path(assert_safe_target(rlvr_path))
    safe_db = Path(assert_safe_target(flywheel_db))
    safe_out = Path(assert_safe_target(out_path))

    per_world: Dict[str, Dict[str, Any]] = {}
    rlvr_rows = 0
    if safe_rlvr.is_file():
        for line in safe_rlvr.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            rlvr_rows += 1
            wid = str(obj.get("world_id") or "unknown")
            w = per_world.setdefault(wid, {
                "rlvr_runs": 0, "bored_sum": 0.0, "frust_sum": 0.0, "flow_sum": 0.0, "mind_samples": 0,
                "surveys": 0, "nps_sum": 0.0, "fun_sum": 0.0, "onb_sum": 0.0,
            })
            w["rlvr_runs"] += 1
            ms = obj.get("final_mind_state")
            if isinstance(ms, dict):
                w["mind_samples"] += 1
                w["bored_sum"] += float(ms.get("boredom_fatigue", 0.2))
                w["frust_sum"] += float(ms.get("frustration_friction", 0.2))
                w["flow_sum"] += float(ms.get("flow_tension", 0.5))

    if safe_db.is_file():
        try:
            con = sqlite3.connect(f"file:{safe_db}?mode=ro", uri=True)
            rows = con.execute(
                "SELECT world_id, nps_score, onboarding_score, fun_score FROM mel_rebirth_surveys"
            ).fetchall()
            for wid, nps, onb, fun in rows:
                w = per_world.setdefault(str(wid), {
                    "rlvr_runs": 0, "bored_sum": 0.0, "frust_sum": 0.0, "flow_sum": 0.0, "mind_samples": 0,
                    "surveys": 0, "nps_sum": 0.0, "fun_sum": 0.0, "onb_sum": 0.0,
                })
                w["surveys"] += 1
                w["nps_sum"] += float(nps or 0)
                w["onb_sum"] += float(onb or 0)
                w["fun_sum"] += float(fun or 0)
            con.close()
        except Exception:
            pass

    director_priors: Dict[str, Any] = {}
    for wid, st in sorted(per_world.items()):
        n_s = max(1, st["surveys"])
        n_m = max(1, st["mind_samples"])
        avg_nps = round(st["nps_sum"] / n_s, 2) if st["surveys"] else None
        avg_fun = round(st["fun_sum"] / n_s, 2) if st["surveys"] else None
        avg_onb = round(st["onb_sum"] / n_s, 2) if st["surveys"] else None
        bored_rate = round(st["bored_sum"] / n_m, 3) if st["mind_samples"] else 0.20
        frust_rate = round(st["frust_sum"] / n_m, 3) if st["mind_samples"] else 0.20
        interventions: List[str] = []
        if avg_onb is not None and avg_onb < 8.5:
            interventions.append("early_landmark_hint")
        if bored_rate >= 0.35 or (avg_fun is not None and avg_fun < 8.5):
            interventions.append("dynamic_encounter_pulse")
        if frust_rate >= 0.35:
            interventions.append("clear_path_breadcrumb")
        if not interventions:
            interventions.append("ambient_pacing_nudge")
        director_priors[wid] = {
            "rlvr_runs": st["rlvr_runs"],
            "mind_samples": st["mind_samples"],
            "surveys": st["surveys"],
            "avg_nps": avg_nps,
            "avg_fun": avg_fun,
            "avg_onboarding": avg_onb,
            "boredom_rate": bored_rate,
            "frustration_rate": frust_rate,
            "recommended_interventions": interventions,
        }

    report = {
        "schema": "cereworld.flow_director_priors.v1",
        "ts_utc": _now_utc(),
        "total_rlvr_rows": rlvr_rows,
        "worlds_indexed": len(director_priors),
        "per_world": director_priors,
    }
    _write_json_atomic(safe_out, report)
    return {"ok": True, "worlds_indexed": len(director_priors), "total_rlvr_rows": rlvr_rows, "out_path": str(safe_out)}


# ---------------------------------------------------------------------------
# Loop 4 — Mel Multimodal Trailer & Card Watch -> 320-Arm Growth Bandit Priors
# ---------------------------------------------------------------------------

def run_mel_trailer_bandit_prior_sync(
    growth_manifest: Path = DEFAULT_GROWTH_MANIFEST,
    thumb_manifest: Path = DEFAULT_THUMB_MANIFEST,
    out_path: Path = DEFAULT_BANDIT_PRIORS_PATH,
    *,
    max_items: int = 8,
    dry_run: bool = False,
    router_url: str = DEFAULT_ROUTER_URL,
) -> Dict[str, Any]:
    """Watch & rate trailers + thumbnails via Mel Sensory Cortex and emit Bandit Beta priors."""
    safe_gm = Path(assert_safe_target(growth_manifest))
    safe_tm = Path(assert_safe_target(thumb_manifest))
    safe_out = Path(assert_safe_target(out_path))

    gm = json.loads(safe_gm.read_text(encoding="utf-8")) if safe_gm.is_file() else {}
    tm = json.loads(safe_tm.read_text(encoding="utf-8")) if safe_tm.is_file() else {}
    worlds_tm = tm.get("worlds") if isinstance(tm.get("worlds"), dict) else {}

    from cereworld_mel_sensory_cortex import mel_watch_and_rate_trailer

    creatives: List[Dict[str, Any]] = []
    for bucket in ("trailers_60s", "world_ads_10s", "tiktok_ugc_9x16"):
        for item in (gm.get(bucket) or []):
            if isinstance(item, dict):
                creatives.append({**item, "_bucket": bucket})

    # Pick up to max_items spread across distinct worlds first
    selected: List[Dict[str, Any]] = []
    seen_worlds: set[str] = set()
    for item in creatives:
        wid = str(item.get("world_id") or item.get("world") or "")
        if wid and wid not in seen_worlds:
            selected.append(item)
            seen_worlds.add(wid)
        if len(selected) >= max_items:
            break
    for item in creatives:
        if len(selected) >= max_items:
            break
        if item not in selected:
            selected.append(item)

    ratings: List[Dict[str, Any]] = []
    clickbait_flags: List[Dict[str, Any]] = []
    bandit_priors: Dict[str, Dict[str, Any]] = {}

    for item in selected:
        wid = str(item.get("world_id") or item.get("world") or "aethergate_frontier")
        vpath_str = str(item.get("output_path") or item.get("path") or item.get("mp4_path") or "")
        vpath = Path(vpath_str) if vpath_str else None
        if vpath is None or not vpath.is_file():
            continue
        wmeta = worlds_tm.get(wid) if isinstance(worlds_tm.get(wid), dict) else {}
        titles = wmeta.get("title_variants") or wmeta.get("titles") or []
        descs = wmeta.get("description_variants") or wmeta.get("descriptions") or []
        thumbs = wmeta.get("thumbnails") or wmeta.get("variants") or []
        title = str(item.get("title") or (titles[0].get("title") if titles and isinstance(titles[0], dict) else (titles[0] if titles else wid)))
        desc = str(item.get("hook") or item.get("description") or (descs[0].get("description") if descs and isinstance(descs[0], dict) else (descs[0] if descs else f"Explore {wid}")))
        thumb_path: Optional[Path] = None
        if thumbs and isinstance(thumbs[0], dict):
            tp = str(thumbs[0].get("path") or thumbs[0].get("output_path") or "")
            if tp and Path(tp).is_file():
                thumb_path = Path(tp)

        res = mel_watch_and_rate_trailer(
            world_id=wid,
            video_path=vpath,
            title=title,
            description=desc,
            thumb_path=thumb_path,
            router_url=router_url,
            dry_run=dry_run,
        )
        verdict = res.get("verdict") or {}
        hook = float(verdict.get("hook_score_10", 5.0))
        vis = float(verdict.get("visual_craft_10", 5.0))
        aud = float(verdict.get("audio_fit_10", 5.0))
        prom = float(verdict.get("promise_match_10", 5.0))
        composite = round((hook + vis + aud + prom) / 4.0, 2)
        alpha = round(1.0 + max(0.0, composite / 2.0), 2)
        beta = round(1.0 + max(0.0, (10.0 - composite) / 2.0), 2)
        entry = {
            "world_id": wid,
            "creative_id": str(item.get("id") or vpath.stem),
            "bucket": str(item.get("_bucket") or ""),
            "title": title[:120],
            "composite_10": composite,
            "verdict": verdict,
            "audio_mood": str((res.get("audio_sense") or {}).get("acoustic_mood") or ""),
            "bandit_prior": {"alpha": alpha, "beta": beta},
        }
        ratings.append(entry)
        bandit_priors[f"{wid}::{entry['creative_id']}"] = {
            "world_id": wid,
            "alpha": alpha,
            "beta": beta,
            "composite_10": composite,
            "would_click": bool(verdict.get("would_click", False)),
            "top_fix": str(verdict.get("top_fix") or "")[:200],
        }
        if prom < 6.0 and not dry_run:
            clickbait_flags.append({
                "world_id": wid,
                "creative_id": entry["creative_id"],
                "promise_match_10": prom,
                "top_fix": str(verdict.get("top_fix") or "")[:200],
            })
        if not dry_run and res.get("ok"):
            try:
                from cereworld_mel_autobiographical_memory import MelAutobiographicalMemory
                MelAutobiographicalMemory().record_episode(
                    mel_persona="mel_trailer_critic",
                    world_id=wid,
                    source_system="mel_trailer_watch",
                    category="trailer_critique",
                    summary=f"Watched {entry['creative_id']} ({composite}/10, click={verdict.get('would_click')}): {verdict.get('spoken_reaction', '')}"[:260],
                    sentiment=round((composite - 5.0) / 5.0, 2),
                    tags=["trailer_watch", entry["bucket"], f"score_{int(round(composite))}"],
                    dedupe_key=f"trailer_watch_{wid}_{entry['creative_id']}",
                )
            except Exception:
                pass

    report = {
        "schema": "cereworld.mel_bandit_warmstart_priors.v1",
        "ts_utc": _now_utc(),
        "dry_run": dry_run,
        "evaluated_count": len(ratings),
        "clickbait_flags": clickbait_flags,
        "bandit_priors": bandit_priors,
        "ratings": ratings,
    }
    _write_json_atomic(safe_out, report)
    return {
        "ok": True,
        "evaluated_count": len(ratings),
        "clickbait_flags_count": len(clickbait_flags),
        "out_path": str(safe_out),
        "ratings": ratings,
    }


# ---------------------------------------------------------------------------
# Loop 5 — Real-Human vs. Mel Reality-Gap Calibrator
# ---------------------------------------------------------------------------

def _kendall_tau(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 or dy == 0:
                continue
            if dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denom = concordant + discordant
    if denom == 0:
        return 0.0
    return round((concordant - discordant) / float(denom), 4)


def compute_human_vs_mel_reality_gap(
    human_db: Path = DEFAULT_HUMAN_DB,
    mel_db: Path = DEFAULT_FLYWHEEL_DB,
    out_path: Path = DEFAULT_REALITY_GAP_PATH,
) -> Dict[str, Any]:
    """Compare real human telemetry in spatial_analytics vs Mel's 20-persona flywheel."""
    safe_h = Path(assert_safe_target(human_db))
    safe_m = Path(assert_safe_target(mel_db))
    safe_out = Path(assert_safe_target(out_path))

    human_by_world: Dict[str, Dict[str, Any]] = {}
    total_human_sessions = 0
    if safe_h.is_file():
        try:
            con = sqlite3.connect(f"file:{safe_h}?mode=ro", uri=True)
            cols = {r[1] for r in con.execute("PRAGMA table_info(events)").fetchall()}
            if "world_id" in cols and "session_id" in cols:
                rows = con.execute(
                    "SELECT world_id, COUNT(DISTINCT session_id), COUNT(*) FROM events "
                    "WHERE COALESCE(player_id, '') NOT LIKE 'mel%' GROUP BY world_id"
                ).fetchall()
                for wid, sess_n, ev_n in rows:
                    if not wid:
                        continue
                    sn = int(sess_n or 0)
                    total_human_sessions += sn
                    human_by_world[str(wid)] = {"sessions": sn, "events": int(ev_n or 0), "events_per_session": round(int(ev_n or 0) / max(1, sn), 2)}
            con.close()
        except Exception:
            pass

    mel_by_world: Dict[str, Dict[str, Any]] = {}
    if safe_m.is_file():
        try:
            con = sqlite3.connect(f"file:{safe_m}?mode=ro", uri=True)
            for wid, runs, nps, fun, onb in con.execute(
                "SELECT world_id, COUNT(*), AVG(nps_score), AVG(fun_score), AVG(onboarding_score) "
                "FROM mel_rebirth_surveys GROUP BY world_id"
            ).fetchall():
                mel_by_world[str(wid)] = {
                    "runs": int(runs or 0),
                    "avg_nps": round(float(nps or 0.0), 2),
                    "avg_fun": round(float(fun or 0.0), 2),
                    "avg_onboarding": round(float(onb or 0.0), 2),
                }
            con.close()
        except Exception:
            pass

    overlap = sorted(set(human_by_world) & set(mel_by_world))
    tau: Optional[float] = None
    mae_norm: Optional[float] = None
    if len(overlap) >= 3:
        h_vals = [float(human_by_world[w]["events_per_session"]) for w in overlap]
        m_vals = [float(mel_by_world[w]["avg_fun"]) for w in overlap]
        tau = _kendall_tau(h_vals, m_vals)
        h_max = max(h_vals) or 1.0
        m_max = max(m_vals) or 1.0
        mae_norm = round(sum(abs(h / h_max - m / m_max) for h, m in zip(h_vals, m_vals)) / len(overlap), 4)

    sufficient = total_human_sessions >= 5
    status = "calibrated" if sufficient else "awaiting_more_human_traffic"
    report = {
        "schema": "cereworld.human_vs_mel_calibration.v1",
        "ts_utc": _now_utc(),
        "status": status,
        "total_human_sessions": total_human_sessions,
        "min_human_sessions_for_reweight": 5,
        "overlapping_worlds": overlap,
        "kendall_tau": tau,
        "normalized_mae": mae_norm,
        "human_by_world": human_by_world,
        "mel_by_world": mel_by_world,
        "recommended_reweight": (
            "increase_boredom_sensitivity_on_low_human_dwell_worlds"
            if (sufficient and tau is not None and tau < 0.4)
            else "hold_current_persona_weights"
        ),
    }
    _write_json_atomic(safe_out, report)
    return {
        "ok": True,
        "status": status,
        "total_human_sessions": total_human_sessions,
        "kendall_tau": tau,
        "out_path": str(safe_out),
    }


# ---------------------------------------------------------------------------
# Loop 6 — Threshold-Triggered Guarded Auto-Retrain
# ---------------------------------------------------------------------------

def run_threshold_auto_retrain(
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    state_path: Path = DEFAULT_RETRAIN_STATE_PATH,
    lora_trigger_path: Path = DEFAULT_LORA_TRIGGER_PATH,
    tom_min_rows: int = 8,
    rlvr_min_rows: int = 50,
    dpo_min_rows: int = 50,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Check training data watermarks and trigger CPU/GPU-0 guarded retraining when thresholds are crossed."""
    safe_intake = Path(assert_safe_target(intake_dir))
    safe_state = Path(assert_safe_target(state_path))
    safe_lora_trigger: Optional[Path] = None
    if not dry_run:
        safe_lora_trigger = Path(assert_safe_target(lora_trigger_path))

    # 1. Count current valid rows
    # ToM distill
    distill_path = safe_intake / "cereworld_human_tom_online_distill.jsonl"
    cur_tom = 0
    if distill_path.is_file():
        for line in distill_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj.get("obs_window"), list) and obj["obs_window"]:
                    cur_tom += 1
            except Exception:
                continue

    # RLVR (with non-null final_mind_state)
    rlvr_path = safe_intake / "cereworld_mel_playtest_rlvr.jsonl"
    cur_rlvr = 0
    if rlvr_path.is_file():
        for line in rlvr_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("final_mind_state") is not None:
                    cur_rlvr += 1
            except Exception:
                continue

    # DPO + Vision SFT
    dpo_path = safe_intake / "cereworld_council_taste_dpo.jsonl"
    sft_path = safe_intake / "cereworld_council_vision_sft.jsonl"
    cur_dpo_sft = 0
    for p in (dpo_path, sft_path):
        if p.is_file():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    json.loads(line)
                    cur_dpo_sft += 1
                except Exception:
                    continue

    # 2. Load previous counts from state_path (if present)
    prev_counts: Dict[str, int] = {"tom": 0, "rlvr": 0, "dpo_sft": 0}
    if safe_state.is_file():
        try:
            prev_state = json.loads(safe_state.read_text(encoding="utf-8"))
            pc = prev_state.get("counts") or {}
            prev_counts["tom"] = int(pc.get("tom", 0))
            prev_counts["rlvr"] = int(pc.get("rlvr", 0))
            prev_counts["dpo_sft"] = int(pc.get("dpo_sft", 0))
        except Exception:
            pass

    new_tom = cur_tom - prev_counts["tom"]
    new_rlvr = cur_rlvr - prev_counts["rlvr"]
    new_dpo_sft = cur_dpo_sft - prev_counts["dpo_sft"]

    # Ensure no negative deltas if files were pruned/cleared
    if new_tom < 0: new_tom = cur_tom
    if new_rlvr < 0: new_rlvr = cur_rlvr
    if new_dpo_sft < 0: new_dpo_sft = cur_dpo_sft

    triggered: List[str] = []
    actions: Dict[str, Any] = {}

    # Trigger 1: human_tom_mind_core.pt
    if new_tom >= tom_min_rows:
        triggered.append("tom_distill")
        if not dry_run:
            tom_res = retrain_human_tom_from_distill(
                distill_path=distill_path,
                max_steps=30,
                dry_run=dry_run
            )
            actions["tom_retrain"] = tom_res
        else:
            actions["tom_retrain"] = {"skipped": True, "reason": "dry_run", "would_trigger": True}

    # Trigger 2: flow_fun_churn_head.pt + Flow Director
    if new_rlvr >= rlvr_min_rows:
        triggered.append("rlvr_flow")
        if not dry_run:
            flow_res = sync_playtest_to_flow_director(
                rlvr_path=rlvr_path,
                flywheel_db=DEFAULT_FLYWHEEL_DB,
                out_path=DEFAULT_FLOW_PRIORS_PATH
            )
            actions["flow_sync"] = flow_res
            actions["flow_head_retrain_ready"] = True
            actions["rollback_metadata"] = {
                "checkpoint_backup": "mel_20_flywheel/checkpoints/flow_head_baseline.pt",
                "auto_revert_on_val_regression": True
            }
        else:
            actions["flow_sync"] = {"skipped": True, "reason": "dry_run", "would_trigger": True}
            actions["flow_head_retrain_ready"] = False

    # Trigger 3: Pixel-Taste LoRA v5
    if new_dpo_sft >= dpo_min_rows:
        triggered.append("dpo_sft_lora")
        if not dry_run:
            lora_manifest = {
                "schema": "cereworld.pixel_taste_lora_v5_trigger.v1",
                "ts_utc": _now_utc(),
                "trigger_source": "auto_retrain_watermark",
                "new_pairs": new_dpo_sft,
                "device": "cuda:0",
                "forbidden_gpu": 1,
                "min_val_roc_auc": 0.85,
                "rollback_on_regression": True,
                "baseline_version": "pixel_taste_lora_v4",
                "target_ckpt": "mel_20_flywheel/checkpoints/pixel_taste_lora_v5.pt",
                "status": "ready_to_execute"
            }
            if safe_lora_trigger is not None:
                _write_json_atomic(safe_lora_trigger, lora_manifest)
            actions["lora_trigger"] = lora_manifest
        else:
            actions["lora_trigger"] = {"skipped": True, "reason": "dry_run", "would_trigger": True}

    # Persist updated watermark counts ONLY for streams that actually triggered & succeeded
    next_counts = {
        "tom": 0 if cur_tom < prev_counts["tom"] else prev_counts["tom"],
        "rlvr": 0 if cur_rlvr < prev_counts["rlvr"] else prev_counts["rlvr"],
        "dpo_sft": 0 if cur_dpo_sft < prev_counts["dpo_sft"] else prev_counts["dpo_sft"],
    }
    if not dry_run:
        if "tom_distill" in triggered and actions.get("tom_retrain", {}).get("ok") and not actions.get("tom_retrain", {}).get("skipped"):
            next_counts["tom"] = cur_tom
        if "rlvr_flow" in triggered and actions.get("flow_sync", {}).get("ok"):
            next_counts["rlvr"] = cur_rlvr
        if "dpo_sft_lora" in triggered and isinstance(actions.get("lora_trigger"), dict):
            next_counts["dpo_sft"] = cur_dpo_sft
        state_payload = {
            "schema": "cereworld.auto_retrain_state.v1",
            "ts_utc": _now_utc(),
            "counts": next_counts,
        }
        _write_json_atomic(safe_state, state_payload)

    return {
        "ok": True,
        "dry_run": dry_run,
        "triggered": triggered,
        "deltas": {
            "tom": new_tom,
            "rlvr": new_rlvr,
            "dpo_sft": new_dpo_sft
        },
        "counts": {
            "tom": cur_tom,
            "rlvr": cur_rlvr,
            "dpo_sft": cur_dpo_sft
        },
        "actions": actions
    }


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mel_loops_st_") as td:
        tdir = Path(td)
        # 1. Loop 1: emit + dry_run retrain
        r1 = emit_tom_online_distill(
            obs_window=[[0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.6, 0.7, 0.3]],
            mel_id="mel_st", persona_id="cozy_explorer", world_id="zen_sanctuary",
            tom_gut={"tom_surprise_shift": 0.15, "inferred_archetype": "explorer"},
            vlm_emotion="frustrated", vlm_thought="Stuck near the bridge with no clear prompt.",
            out_path=tdir / "tom_distill.jsonl",
        )
        assert r1["emitted"] is True and r1["divergence"] > 0.30
        r1_ret = retrain_human_tom_from_distill(tdir / "tom_distill.jsonl", dry_run=True)
        assert r1_ret["ok"] is True and r1_ret["skipped"] is True

        # 2. Loop 2: Council SFT + DPO + Lift
        prev_d = {"digest_id": "d_prev", "cycle_num": 1, "avg_council_score": 7.0, "rebirth_surveys": [{"fun_score": 8.0}]}
        cur_d = {"digest_id": "d_cur", "cycle_num": 2, "avg_council_score": 8.5, "p0_count": 0, "p1_count": 0, "rebirth_surveys": [{"fun_score": 9.2}]}
        c_rep = {"contact_sheet_path": "/tmp/s.jpg", "judges": [
            {"slot": "fusen-local", "ok": True, "score_0_10": 8.8, "verdict": "Sharp lighting and clear landmarks across all 8 worlds."},
            {"slot": "pixel-taste-v4", "ok": True, "score_0_10": 7.2, "verdict": "anchor slight edge"},
        ]}
        r2 = harvest_council_digest_training(cur_d, c_rep, prev_digest=prev_d, intake_dir=tdir)
        assert r2["sft_added"] == 1 and r2["dpo_added"] == 1 and r2["rlvr_added"] == 1

        # 3. Loop 3: Flow Director priors
        r3 = sync_playtest_to_flow_director(out_path=tdir / "flow_priors.json")
        assert r3["ok"] is True and (tdir / "flow_priors.json").is_file()

        # 4. Loop 4: Trailer & Bandit warm-start (dry_run)
        r4 = run_mel_trailer_bandit_prior_sync(out_path=tdir / "bandit_priors.json", max_items=2, dry_run=True)
        assert r4["ok"] is True and r4["evaluated_count"] >= 1

        # 5. Loop 5: Human-vs-Mel reality gap
        r5 = compute_human_vs_mel_reality_gap(out_path=tdir / "reality_gap.json")
        assert r5["ok"] is True and (tdir / "reality_gap.json").is_file()

        # 6. Loop 6: Threshold-triggered auto-retrain (verify sub-threshold holds watermark & crossing advances only triggered stream)
        st_path = tdir / "retrain_state.json"
        lora_trig = tdir / "lora_trigger.json"
        r6_sub = run_threshold_auto_retrain(
            intake_dir=tdir, state_path=st_path, lora_trigger_path=lora_trig,
            tom_min_rows=8, rlvr_min_rows=50, dpo_min_rows=5, dry_run=False,
        )
        assert r6_sub["ok"] is True and r6_sub["triggered"] == []
        saved_sub = json.loads(st_path.read_text(encoding="utf-8"))["counts"]
        assert saved_sub["dpo_sft"] == 0, saved_sub  # sub-threshold (2 < 5) must NOT advance watermark!
        r6_hit = run_threshold_auto_retrain(
            intake_dir=tdir, state_path=st_path, lora_trigger_path=lora_trig,
            tom_min_rows=8, rlvr_min_rows=50, dpo_min_rows=2, dry_run=False,
        )
        assert "dpo_sft_lora" in r6_hit["triggered"] and lora_trig.is_file()
        saved_hit = json.loads(st_path.read_text(encoding="utf-8"))["counts"]
        assert saved_hit["dpo_sft"] == 2 and saved_hit["tom"] == 0, saved_hit
        r6 = r6_hit

        return {
            "ok": True,
            "schema": SCHEMA,
            "WrongAcc": 0,
            "loop1": r1,
            "loop2": r2,
            "loop3": {"worlds_indexed": r3["worlds_indexed"], "total_rlvr_rows": r3["total_rlvr_rows"]},
            "loop4": {"evaluated_count": r4["evaluated_count"]},
            "loop5": {"status": r5["status"], "total_human_sessions": r5["total_human_sessions"]},
            "loop6": {"triggered": r6["triggered"], "dry_run": r6["dry_run"]},
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Mel Closed-Loop Learning & Calibration Pipelines (Loops 1-5)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--max-trailers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if args.run_all:
        out = {
            "schema": SCHEMA,
            "ts_utc": _now_utc(),
            "loop3_flow_director": sync_playtest_to_flow_director(),
            "loop4_trailer_bandit": run_mel_trailer_bandit_prior_sync(max_items=args.max_trailers, dry_run=args.dry_run),
            "loop5_reality_gap": compute_human_vs_mel_reality_gap(),
            "loop6_auto_retrain": run_threshold_auto_retrain(dry_run=args.dry_run),
        }
        print(json.dumps(out, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
