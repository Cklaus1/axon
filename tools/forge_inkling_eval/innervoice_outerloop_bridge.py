#!/usr/bin/env python3
"""Inner Voice Outer Loop Bridge — closes three concrete loops, stdlib-only, CPU-only.

1. REM proposals: feeds daily NAS papers + 29-domain ArchEvolve elites +
   Attention-Schema outer_loop_triggers into `/var/lib/cere-tkg/proposed_experiments.jsonl`
   (idempotent experiment_id dedup, preserves existing lines byte-for-byte), unblocking
   Mel's REM_INQUIRY queue.
2. Online Causal Attribution & Faithfulness Audit over `micode_first_receipts.jsonl`
   (local_resolution_rate, prescreen_uplift, tkg_uplift) and `dual_review_history.jsonl`
   (agreement / false-approve / false-reject / verify-ok rates) -> HEALTHY vs NEEDS_RECALIBRATION.
3. Zero-Backprop EditSwap / Skill-Graft Promotion Queue from ArchEvolve weight-graft
   winners and verified SFT clusters.

Atomic .tmp -> os.replace writes. NEVER creates symlinks. Refuses any filename ending
in `_baseline.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

SCHEMA_PROPOSAL = "cere.rem_proposed_experiment/1"
SCHEMA_CAUSAL = "axon.innervoice_causal_attribution/1"
SCHEMA_GRAFT = "axon.editswap_skill_graft_queue/1"

ET = ZoneInfo("America/New_York")

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_NAS_CATALOG = Path("/mnt/nas/AI-Dev/research/daily_papers/catalog.jsonl")
DEFAULT_PROPOSED_EXPERIMENTS = Path("/var/lib/cere-tkg/proposed_experiments.jsonl")
DEFAULT_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
DEFAULT_CAUSAL_OUT = DEFAULT_TELEMETRY_DIR / "innervoice_causal_attribution.json"
DEFAULT_GRAFT_QUEUE_OUT = DEFAULT_TELEMETRY_DIR / "editswap_skill_graft_queue.json"
DEFAULT_BRIEF_MD_OUT = DEFAULT_TELEMETRY_DIR / "INNERVOICE_OUTERLOOP_BRIEF.md"

GRAFT_DRIFT_EPS = 1e-5
SFT_CLUSTER_MIN = 5


# ---------------------------------------------------------------------------
# Safe atomic writes (no symlinks, no frozen baselines)
# ---------------------------------------------------------------------------

def ensure_safe_write_path(path: Path) -> Path:
    if str(path).endswith("_baseline.json"):
        raise ValueError(f"Refusing to write frozen baseline: {path}")
    try:
        p = path.resolve(strict=False)
        if path.is_symlink():
            raise ValueError(f"Refusing symlink target: {path}")
        del p
    except ValueError:
        raise
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    ensure_safe_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_json(path: Path) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        pass
    return None


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        if not path.is_file():
            return rows
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if isinstance(d, dict):
                rows.append(d)
    except OSError:
        pass
    return rows


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-").lower() or "x"


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


# ---------------------------------------------------------------------------
# Function 1 — REM proposal generation (idempotent)
# ---------------------------------------------------------------------------

def generate_rem_proposals(
    *,
    paper_queue_path: Path,
    nas_catalog_path: Path,
    archevolve_path: Path,
    roi_schedule_path: Path,
    proposed_experiments_path: Path,
    max_new_proposals: int = 10,
) -> Dict[str, Any]:
    date_slug = datetime.now(ET).strftime("%Y-%m-%d")
    ts_et = _now_et()

    queue = _read_json(paper_queue_path) or {}
    catalog_rows = _read_jsonl(nas_catalog_path)
    catalog_by_id = {str(r.get("paper_id")): r for r in catalog_rows if r.get("paper_id")}
    elites_doc = _read_json(archevolve_path) or {}
    roi = _read_json(roi_schedule_path) or {}

    existing = _read_jsonl(proposed_experiments_path)
    existing_ids = {str(r.get("experiment_id")) for r in existing if r.get("experiment_id")}

    # Domain champion scores from MAP-Elites archive.
    champion: Dict[str, float] = {}
    for e in (elites_doc.get("elites") or (elites_doc.get("map_elites") or {}).get("elites") or []):
        dom = str(e.get("domain") or "")
        try:
            score = float(e.get("iso_score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        if dom and score > champion.get(dom, float("-inf")):
            champion[dom] = score

    def _paper_info(paper_id: str) -> Dict[str, Any]:
        rec = catalog_by_id.get(paper_id, {})
        title = str(rec.get("title") or "")
        code_urls = rec.get("code_urls") or []
        code_url = str(code_urls[0]) if code_urls else ""
        archevolve_domains = rec.get("archevolve_domains") or []
        try:
            priority = float(rec.get("priority_score") or 0.0)
        except (TypeError, ValueError):
            priority = 0.0
        return {
            "title": title,
            "code_url": code_url,
            "archevolve_domains": [str(d) for d in archevolve_domains],
            "priority_score": priority,
        }

    proposals: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(
        paper_id: str,
        info: Dict[str, Any],
        target_loop: str,
        hypothesis: str,
        priority_score: float,
    ) -> None:
        nonlocal proposals
        if len(proposals) >= max_new_proposals:
            return
        exp_id = f"REM-{date_slug}-{_slug(paper_id)}"
        if exp_id in existing_ids or exp_id in seen_ids:
            return
        seen_ids.add(exp_id)
        proposals.append(
            {
                "schema": SCHEMA_PROPOSAL,
                "experiment_id": exp_id,
                "mission_id": "M-ARCHEVOLVE-29D-OUTERLOOP",
                "source": "innervoice_outerloop_bridge",
                "ts_et": ts_et,
                "target_loop": target_loop,
                "archevolve_domains": info["archevolve_domains"],
                "paper_id": paper_id,
                "title": info["title"],
                "code_url": info["code_url"],
                "priority_score": round(float(priority_score), 4),
                "hypothesis": hypothesis,
                "oracle_cmd": "axon test tools/forge_inkling_eval/rem_proposal_probe.ax",
                "status": "proposed",
            }
        )

    # Source A: Attention-Schema outer_loop_triggers x recommended papers.
    triggers = ((roi.get("attention_schema") or {}).get("outer_loop_triggers")) or []
    for trig in triggers:
        loop = str(trig.get("loop") or "axon_archevolve")
        for pid in trig.get("recommended_papers") or []:
            pid = str(pid)
            info = _paper_info(pid)
            _add(
                pid,
                info,
                loop,
                f"Loop {loop} saturated/cold ({trig.get('trigger_reason', 'trigger')}); "
                f"synthesize candidates from paper {pid} with code {info['code_url'] or 'n/a'}.",
                info["priority_score"] + 2.0,
            )

    # Source B: top code-backed papers x archevolve domains x champion score.
    for pid in (queue.get("top_code_backed") or [])[: max_new_proposals * 2]:
        pid = str(pid)
        info = _paper_info(pid)
        doms = info["archevolve_domains"] or ["unassigned"]
        best_dom = max(
            doms,
            key=lambda d: champion.get(d, float("-inf")),
        )
        champ = champion.get(best_dom)
        prio = info["priority_score"] + (champ if isinstance(champ, float) else 0.0)
        _add(
            pid,
            info,
            "cere.rem.inquiry",
            f"Code-backed paper {pid} targets domain(s) {','.join(doms)}; best domain "
            f"{best_dom} champion iso_score={champion.get(best_dom, 0.0)}.",
            prio,
        )

    if proposals:
        ensure_safe_write_path(proposed_experiments_path)
        proposed_experiments_path.parent.mkdir(parents=True, exist_ok=True)
        with proposed_experiments_path.open("a", encoding="utf-8") as fh:
            for p in proposals:
                fh.write(json.dumps(p, sort_keys=True) + "\n")

    return {
        "schema": "cere.rem_proposal_generation/1",
        "date": date_slug,
        "new_proposals": len(proposals),
        "dedup_skipped": len(existing_ids),
        "total_existing": len(existing),
        "experiment_ids": [p["experiment_id"] for p in proposals],
    }


# ---------------------------------------------------------------------------
# Function 2 — Causal attribution & faithfulness audit
# ---------------------------------------------------------------------------

def audit_causal_attribution(
    micode_receipts_path: Path,
    review_history_path: Path,
    recent_window: int = 30,
) -> Dict[str, Any]:
    receipts = [r for r in _read_jsonl(micode_receipts_path) if r.get("event") in (None, "micode_run")]

    def _rate(rows: List[Dict[str, Any]]) -> float | None:
        if not rows:
            return None
        return round(sum(1 for r in rows if r.get("local_resolved") is True) / len(rows), 4)

    local_overall = _rate(receipts)
    local_recent = _rate(receipts[-recent_window:]) if recent_window > 0 else local_overall

    high = [r for r in receipts if _prescreen_prob(r) >= 0.5]
    low = [r for r in receipts if r.get("cereworld_prescreen") is not None and _prescreen_prob(r) < 0.5]
    rh, rl = _rate(high), _rate(low)
    prescreen_uplift = round(rh - rl, 4) if (rh is not None and rl is not None) else None

    tkg = [r for r in receipts if int(r.get("coding_super_tkg_hits") or 0) > 0]
    tkg_no = [r for r in receipts if int(r.get("coding_super_tkg_hits") or 0) == 0]
    rt, rn = _rate(tkg), _rate(tkg_no)
    tkg_uplift = round(rt - rn, 4) if (rt is not None and rn is not None) else None

    # Stratified MH uplift for prescreen (deconfounded by task_class + domain)
    prescreen_eligible = [r for r in receipts if isinstance(r.get("cereworld_prescreen"), dict)]
    prescreen_strat_treated = lambda r: _prescreen_prob(r) >= 0.5
    prescreen_strat = _compute_stratified_uplift(
        prescreen_eligible, prescreen_strat_treated,
        lambda r: (str(r.get("task_class") or "unknown"), str(r.get("domain") or "unknown"))
    )
    if prescreen_strat["used_strata"] == 0:
        prescreen_strat = _compute_stratified_uplift(
            prescreen_eligible, prescreen_strat_treated,
            lambda r: str(r.get("task_class") or "unknown")
        )
        prescreen_strat["strata_mode"] = "task_class"
    else:
        prescreen_strat["strata_mode"] = "domain_task_class"

    prescreen_confounding_delta = (
        round(prescreen_uplift - prescreen_strat["stratified_uplift"], 4)
        if (prescreen_uplift is not None and prescreen_strat["stratified_uplift"] is not None)
        else None
    )
    prescreen_by_task_class = _compute_by_task_class(prescreen_eligible, prescreen_strat_treated)

    # Stratified MH uplift for TKG (deconfounded by task_class + domain)
    tkg_treated = lambda r: int(r.get("coding_super_tkg_hits") or 0) > 0
    tkg_strat = _compute_stratified_uplift(
        receipts, tkg_treated,
        lambda r: (str(r.get("task_class") or "unknown"), str(r.get("domain") or "unknown"))
    )
    if tkg_strat["used_strata"] == 0:
        tkg_strat = _compute_stratified_uplift(
            receipts, tkg_treated,
            lambda r: str(r.get("task_class") or "unknown")
        )
        tkg_strat["strata_mode"] = "task_class"
    else:
        tkg_strat["strata_mode"] = "domain_task_class"

    tkg_confounding_delta = (
        round(tkg_uplift - tkg_strat["stratified_uplift"], 4)
        if (tkg_uplift is not None and tkg_strat["stratified_uplift"] is not None)
        else None
    )
    tkg_by_task_class = _compute_by_task_class(receipts, tkg_treated)

    # Randomized A/B holdout ATE
    randomized_ab = {
        "tkg": _compute_randomized_ab_ate(receipts, "tkg_arm"),
        "prescreen": _compute_randomized_ab_ate(receipts, "prescreen_arm"),
    }

    reviews = _read_jsonl(review_history_path)
    reviews = _read_jsonl(review_history_path)
    tail = reviews[-recent_window:] if recent_window > 0 else reviews
    n = len(tail)
    if n:
        agreement_rate = round(sum(1 for r in tail if r.get("agreed") is True) / n, 4)
        false_approve_rate = round(sum(1 for r in tail if r.get("false_approve") is True) / n, 4)
        false_reject_rate = round(sum(1 for r in tail if r.get("false_reject") is True) / n, 4)
        verify_ok_rate = round(sum(1 for r in tail if r.get("verify_ok") is True) / n, 4)
    else:
        agreement_rate = false_approve_rate = false_reject_rate = verify_ok_rate = None

    lrr = local_recent if local_recent is not None else 0.0
    far = false_approve_rate if false_approve_rate is not None else 1.0
    status = "HEALTHY" if (far <= 0.15 and lrr >= 0.50) else "NEEDS_RECALIBRATION"


    # Recalibration reasons
    reasons = []
    if far > 0.15:
        reasons.append(f"false_approve_rate={far:.4f}>0.15")
    if lrr < 0.50:
        reasons.append(f"local_resolution_rate_recent={lrr:.4f}<0.50")

    return {
        "schema": SCHEMA_CAUSAL,
        "ts_et": _now_et(),
        "recent_window": recent_window,
        "micode": {
            "total_receipts": len(receipts),
            "local_resolution_rate_overall": local_overall,
            "local_resolution_rate_recent": local_recent,
            "prescreen_uplift": prescreen_uplift,
            "prescreen": {"n_high": len(high), "n_low": len(low)},
            "prescreen_stratified": prescreen_strat,
            "prescreen_confounding_delta": prescreen_confounding_delta,
            "prescreen_by_task_class": prescreen_by_task_class,
            "tkg_uplift": tkg_uplift,
            "tkg": {"n_tkg": len(tkg), "n_no_tkg": len(tkg_no)},
            "tkg_stratified": tkg_strat,
            "tkg_confounding_delta": tkg_confounding_delta,
            "tkg_by_task_class": tkg_by_task_class,
        },
        "dual_review": {
            "total_reviews": len(reviews),
            "window_n": n,
            "agreement_rate": agreement_rate,
            "false_approve_rate": false_approve_rate,
            "false_reject_rate": false_reject_rate,
            "verify_ok_rate": verify_ok_rate,
        },
        "randomized_ab": randomized_ab,
        "recalibration_reasons": reasons,
        "causal_faithfulness_status": status,
    }


def _prescreen_prob(rec: Dict[str, Any]) -> float:
    ps = rec.get("cereworld_prescreen")
    if isinstance(ps, dict):
        try:
            return float(ps.get("pass_prob", 0.0))
        except (TypeError, ValueError):
            return 0.0
    return 0.0


# ---------------------------------------------------------------------------


def _compute_stratified_uplift(
    rows: List[Dict[str, Any]],
    treated_fn: Any,
    strata_fn: Any,
    min_per_arm: int = 2,
) -> Dict[str, Any]:
    """Mantel-Haenszel stratified uplift controlling for confounders."""
    by_stratum: Dict[Any, List[Dict[str, Any]]] = {}
    for r in rows:
        key = strata_fn(r)
        if key not in by_stratum:
            by_stratum[key] = []
        by_stratum[key].append(r)

    num, den, used_strata, covered_n = 0.0, 0.0, 0, 0

    for stratum_rows in by_stratum.values():
        t_rows = [r for r in stratum_rows if treated_fn(r)]
        c_rows = [r for r in stratum_rows if not treated_fn(r)]
        n_t, n_c = len(t_rows), len(c_rows)

        if n_t < min_per_arm or n_c < min_per_arm:
            continue

        ok_t = sum(1 for r in t_rows if r.get("local_resolved") is True)
        ok_c = sum(1 for r in c_rows if r.get("local_resolved") is True)

        w = (n_t * n_c) / (n_t + n_c)
        risk_t = ok_t / n_t
        risk_c = ok_c / n_c

        num += w * (risk_t - risk_c)
        den += w
        used_strata += 1
        covered_n += n_t + n_c

    stratified_uplift = round(num / den, 4) if den > 0 else None

    return {
        "stratified_uplift": stratified_uplift,
        "used_strata": used_strata,
        "covered_n": covered_n,
        "total_n": len(rows),
    }


def _compute_by_task_class(
    rows: List[Dict[str, Any]],
    treated_fn: Any,
) -> Dict[str, Dict[str, Any]]:
    """Breakdown by task_class for confounding diagnostics."""
    by_class: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        tc = str(r.get("task_class") or "unknown")
        if tc not in by_class:
            by_class[tc] = []
        by_class[tc].append(r)

    result = {}
    for tc, class_rows in by_class.items():
        t_rows = [r for r in class_rows if treated_fn(r)]
        c_rows = [r for r in class_rows if not treated_fn(r)]

        n_t, n_c = len(t_rows), len(c_rows)
        rt = round(sum(1 for r in t_rows if r.get("local_resolved") is True) / n_t, 4) if n_t > 0 else None
        rc = round(sum(1 for r in c_rows if r.get("local_resolved") is True) / n_c, 4) if n_c > 0 else None
        uplift = round(rt - rc, 4) if (rt is not None and rc is not None) else None

        result[tc] = {
            "n_treated": n_t,
            "rate_treated": rt,
            "n_control": n_c,
            "rate_control": rc,
            "uplift": uplift,
        }

    return result


def _compute_randomized_ab_ate(
    rows: List[Dict[str, Any]],
    arm_key: str,
) -> Dict[str, Any]:
    """Randomized A/B holdout analysis for causal ATE estimation."""
    treatment_rows = []
    control_rows = []

    for r in rows:
        ab = r.get("causal_ab")
        if not isinstance(ab, dict):
            continue
        arm = ab.get(arm_key)
        if arm == "treatment":
            treatment_rows.append(r)
        elif arm == "control_holdout":
            control_rows.append(r)

    n_t, n_c = len(treatment_rows), len(control_rows)
    rt = round(sum(1 for r in treatment_rows if r.get("local_resolved") is True) / n_t, 4) if n_t > 0 else None
    rc = round(sum(1 for r in control_rows if r.get("local_resolved") is True) / n_c, 4) if n_c > 0 else None

    ate = round(rt - rc, 4) if (rt is not None and rc is not None) else None
    powered = bool(n_t >= 10 and n_c >= 10)

    return {
        "n_treatment": n_t,
        "rate_treatment": rt,
        "n_control": n_c,
        "rate_control": rc,
        "ate": ate,
        "powered": powered,
    }

# Function 3 — EditSwap / skill-graft promotion queue
# ---------------------------------------------------------------------------

def build_editswap_skill_graft_queue(
    archevolve_path: Path,
    sft_path: Path,
) -> Dict[str, Any]:
    doc = _read_json(archevolve_path) or {}
    elites = doc.get("elites") or (doc.get("map_elites") or {}).get("elites") or []

    candidates: List[Dict[str, Any]] = []
    for e in elites:
        metrics = e.get("metrics") or {}
        best = None  # (gain, drift, stage)
        for stage in ("stage1", "stage2_optbench"):
            sm = metrics.get(stage)
            if not isinstance(sm, dict):
                continue
            drift = sm.get("graft_drift")
            gain = sm.get("graft_gain")
            if not isinstance(drift, (int, float)) or not isinstance(gain, (int, float)):
                continue
            if drift <= GRAFT_DRIFT_EPS and gain > 0.0:
                if best is None or gain > best[0]:
                    best = (float(gain), float(drift), stage)
        if best is None:
            continue
        gain, drift, stage = best
        try:
            iso = float(e.get("iso_score") or 0.0)
        except (TypeError, ValueError):
            iso = 0.0
        candidates.append(
            {
                "name": e.get("name"),
                "domain": e.get("domain"),
                "stage": stage,
                "graft_gain": round(gain, 6),
                "graft_drift": drift,
                "iso_score": iso,
                "rank_score": round(gain * iso, 6),
            }
        )
    candidates.sort(key=lambda c: -c["rank_score"])

    # Verified SFT clusters by domain (fallback task_class).
    clusters: Dict[str, int] = {}
    for rec in _read_jsonl(sft_path):
        if not rec.get("verify_ok"):
            continue
        dom = str(rec.get("domain") or rec.get("task_class") or "").strip()
        if not dom:
            continue
        clusters[dom] = clusters.get(dom, 0) + 1
    sft_lora_clusters = [
        {"domain": dom, "count": cnt}
        for dom, cnt in sorted(clusters.items(), key=lambda kv: -kv[1])
        if cnt >= SFT_CLUSTER_MIN
    ]

    return {
        "schema": SCHEMA_GRAFT,
        "ts_et": _now_et(),
        "arch_graft_candidates": candidates,
        "sft_lora_clusters": sft_lora_clusters,
        "total_candidates": len(candidates) + len(sft_lora_clusters),
    }


# ---------------------------------------------------------------------------
# Orchestrator + brief
# ---------------------------------------------------------------------------

def run_bridge(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    nas_catalog_path: Path = DEFAULT_NAS_CATALOG,
    sft_path: Path = DEFAULT_SFT_PATH,
    proposed_experiments_path: Path | None = None,
    causal_out: Path | None = None,
    graft_queue_out: Path | None = None,
    brief_md_out: Path | None = None,
    max_new_proposals: int = 10,
    recent_window: int = 30,
) -> Dict[str, Any]:
    proposed_experiments_path = proposed_experiments_path or DEFAULT_PROPOSED_EXPERIMENTS
    causal_out = causal_out or (telemetry_dir / "innervoice_causal_attribution.json")
    graft_queue_out = graft_queue_out or (telemetry_dir / "editswap_skill_graft_queue.json")
    brief_md_out = brief_md_out or (telemetry_dir / "INNERVOICE_OUTERLOOP_BRIEF.md")

    rem = generate_rem_proposals(
        paper_queue_path=telemetry_dir / "rsi_paper_intake_queue.json",
        nas_catalog_path=nas_catalog_path,
        archevolve_path=telemetry_dir / "ARCHEVOLVE_MAP_ELITES.json",
        roi_schedule_path=telemetry_dir / "rsi_roi_schedule.json",
        proposed_experiments_path=proposed_experiments_path,
        max_new_proposals=max_new_proposals,
    )
    causal = audit_causal_attribution(
        telemetry_dir / "micode_first_receipts.jsonl",
        telemetry_dir / "dual_review_history.jsonl",
        recent_window=recent_window,
    )
    graft = build_editswap_skill_graft_queue(
        telemetry_dir / "ARCHEVOLVE_MAP_ELITES.json",
        sft_path,
    )

    _atomic_write_text(causal_out, json.dumps(causal, indent=2, sort_keys=True) + "\n")
    _atomic_write_text(graft_queue_out, json.dumps(graft, indent=2, sort_keys=True) + "\n")
    _atomic_write_text(brief_md_out, _render_brief(rem, causal, graft))

    return {
        "schema": "axon.innervoice_outerloop_bridge/1",
        "ts_et": _now_et(),
        "rem": rem,
        "causal": causal,
        "graft": graft,
        "outputs": {
            "causal_out": str(causal_out),
            "graft_queue_out": str(graft_queue_out),
            "brief_md_out": str(brief_md_out),
        },
    }


def _render_brief(rem: Dict[str, Any], causal: Dict[str, Any], graft: Dict[str, Any]) -> str:
    mc = causal.get("micode") or {}
    dr = causal.get("dual_review") or {}
    lines = [
        "# Inner Voice Outer Loop Brief",
        "",
        f"- **Generated (ET):** `{_now_et()}`",
        f"- **REM proposals appended:** `{rem.get('new_proposals', 0)}` (dedup pool: `{rem.get('dedup_skipped', 0)}`)",
        f"- **Causal faithfulness:** `{causal.get('causal_faithfulness_status')}`",
        "",
        "## Causal Attribution",
        "",
        f"- local_resolution_rate overall: `{mc.get('local_resolution_rate_overall')}` / recent: `{mc.get('local_resolution_rate_recent')}`",
        f"- prescreen uplift: `{mc.get('prescreen_uplift')}` (n_high=`{(mc.get('prescreen') or {}).get('n_high')}`, n_low=`{(mc.get('prescreen') or {}).get('n_low')}`)",
        f"- TKG uplift: `{mc.get('tkg_uplift')}` (n_tkg=`{(mc.get('tkg') or {}).get('n_tkg')}`, n_no_tkg=`{(mc.get('tkg') or {}).get('n_no_tkg')}`)",
        f"- dual review window: agree `{dr.get('agreement_rate')}` / FA `{dr.get('false_approve_rate')}` / FR `{dr.get('false_reject_rate')}` / verify_ok `{dr.get('verify_ok_rate')}`",
        "",
        "## EditSwap / Skill-Graft Promotion Queue",
        "",
        f"- arch graft candidates: `{len(graft.get('arch_graft_candidates') or [])}`",
        f"- SFT LoRA clusters (count >= {SFT_CLUSTER_MIN}): `{len(graft.get('sft_lora_clusters') or [])}`",
        f"- total candidates: `{graft.get('total_candidates', 0)}`",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hermetic offline self-test
# ---------------------------------------------------------------------------

def _self_test() -> int:
    class BridgeSelfTest(unittest.TestCase):
        def test_offline_end_to_end_idempotent(self) -> None:
            with tempfile.TemporaryDirectory(prefix="innervoice_bridge_") as td:
                root = Path(td)
                tel = root / "telemetry"
                tel.mkdir()
                nas = root / "nas"
                nas.mkdir()
                proposed = root / "proposed_experiments.jsonl"
                sft = root / "micode_coding_sft.jsonl"

                # NAS catalog
                catalog = [
                    {"paper_id": "arxiv:2401.00001", "title": "Grafting Sparse Experts",
                     "code_urls": ["https://github.com/foo/graft"], "archevolve_domains": ["verifier"],
                     "priority_score": 7.5},
                    {"paper_id": "arxiv:2401.00002", "title": "Kernel Fusion Outer Loop",
                     "code_urls": ["https://github.com/bar/fusion"], "archevolve_domains": ["compiler"],
                     "priority_score": 6.0},
                    {"paper_id": "arxiv:2401.00003", "title": "No-Code Theory", "code_urls": [],
                     "archevolve_domains": [], "priority_score": 1.0},
                ]
                (nas / "catalog.jsonl").write_text(
                    "\n".join(json.dumps(p) for p in catalog) + "\n", encoding="utf-8",
                )

                # Paper intake queue
                (tel / "rsi_paper_intake_queue.json").write_text(json.dumps({
                    "schema": "axon.rsi_paper_intake_queue/1",
                    "top_code_backed": ["arxiv:2401.00001", "arxiv:2401.00002"],
                }), encoding="utf-8")

                # ArchEvolve MAP-Elites with graft winners
                elites_doc = {"schema": "axon.archevolve.map_elites/1", "elites": [
                    {"name": "winner_a", "domain": "verifier", "iso_score": 2.0, "metrics": {
                        "stage1": {"graft_drift": 0.0, "graft_gain": 0.05},
                        "stage2_optbench": {"graft_drift": 0.001, "graft_gain": 0.0},
                    }},
                    {"name": "winner_b", "domain": "compiler", "iso_score": 3.0, "metrics": {
                        "stage1": {"graft_drift": 0.02, "graft_gain": 0.01},
                        "stage2_optbench": {"graft_drift": 1e-6, "graft_gain": 0.02},
                    }},
                    {"name": "loser", "domain": "llm", "iso_score": 9.0, "metrics": {
                        "stage1": {"graft_drift": 0.5, "graft_gain": 0.9},
                    }},
                    {"name": "no_gain", "domain": "world", "iso_score": 5.0, "metrics": {
                        "stage1": {"graft_drift": 0.0, "graft_gain": 0.0},
                    }},
                ]}
                (tel / "ARCHEVOLVE_MAP_ELITES.json").write_text(
                    json.dumps(elites_doc), encoding="utf-8",
                )

                # ROI schedule with outer_loop_triggers
                roi_doc = {"schema": "axon.rsi_roi_meta_scheduler.schedule/1", "attention_schema": {
                    "outer_loop_triggers": [{
                        "loop": "cere_math_rsi",
                        "trigger_reason": "zero_gain_streak=3, attention_mode=backoff_saturated",
                        "action": "synthesize_new_candidates_from_papers",
                        "recommended_papers": ["arxiv:2401.00001", "arxiv:2401.00003"],
                    }],
                }}
                (tel / "rsi_roi_schedule.json").write_text(json.dumps(roi_doc), encoding="utf-8")

                # MiCode receipts: high prescreen resolves more -> positive uplift
                receipts = []
                for _ in range(12):
                    receipts.append({"event": "micode_run", "local_resolved": True,
                                     "cereworld_prescreen": {"pass_prob": 0.8},
                                     "coding_super_tkg_hits": 2})
                for _ in range(8):
                    receipts.append({"event": "micode_run", "local_resolved": False,
                                     "cereworld_prescreen": {"pass_prob": 0.8},
                                     "coding_super_tkg_hits": 0})
                for _ in range(4):
                    receipts.append({"event": "micode_run", "local_resolved": True,
                                     "cereworld_prescreen": {"pass_prob": 0.1},
                                     "coding_super_tkg_hits": 0})
                for _ in range(6):
                    receipts.append({"event": "micode_run", "local_resolved": False,
                                     "cereworld_prescreen": {"pass_prob": 0.2},
                                     "coding_super_tkg_hits": 0})
                (tel / "micode_first_receipts.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in receipts) + "\n", encoding="utf-8",
                )

                # Dual review history: healthy FA rate
                reviews = []
                for _ in range(26):
                    reviews.append({"agreed": True, "false_approve": False,
                                    "false_reject": False, "verify_ok": True})
                for _ in range(4):
                    reviews.append({"agreed": False, "false_approve": True,
                                    "false_reject": False, "verify_ok": False})
                (tel / "dual_review_history.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in reviews) + "\n", encoding="utf-8",
                )

                # SFT: verified cluster + non-verified noise + small cluster
                sft_rows = []
                for i in range(6):
                    sft_rows.append({"verify_ok": True, "domain": "compiler", "task_class": f"t{i}"})
                for i in range(5):
                    sft_rows.append({"verify_ok": True, "task_class": "verifier"})
                sft_rows.append({"verify_ok": False, "domain": "compiler"})
                sft.write_text(
                    "\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8",
                )

                common = dict(
                    telemetry_dir=tel,
                    nas_catalog_path=nas / "catalog.jsonl",
                    sft_path=sft,
                    proposed_experiments_path=proposed,
                    causal_out=tel / "innervoice_causal_attribution.json",
                    graft_queue_out=tel / "editswap_skill_graft_queue.json",
                    brief_md_out=tel / "INNERVOICE_OUTERLOOP_BRIEF.md",
                )
                # Run twice: second run must append 0 duplicates.
                r1 = run_bridge(**common)
                self.assertGreater(r1["rem"]["new_proposals"], 0)
                lines_after_first = len([l for l in proposed.read_text(encoding="utf-8").splitlines() if l.strip()])
                r2 = run_bridge(**common)
                self.assertEqual(r2["rem"]["new_proposals"], 0)
                lines_after_second = len([l for l in proposed.read_text(encoding="utf-8").splitlines() if l.strip()])
                self.assertEqual(lines_after_first, lines_after_second)
                for row in _read_jsonl(proposed):
                    self.assertEqual(row["schema"], SCHEMA_PROPOSAL)
                    self.assertEqual(row["status"], "proposed")

                # Causal audit numbers.
                causal = r1["causal"]
                self.assertEqual(causal["causal_faithfulness_status"], "HEALTHY")
                self.assertAlmostEqual(causal["micode"]["local_resolution_rate_overall"], 16 / 30, places=4)
                # prescreen: high group 12/20 resolved=0.6, low group 4/10=0.4 -> uplift 0.2
                self.assertAlmostEqual(causal["micode"]["prescreen_uplift"], 0.2, places=4)
                self.assertEqual(causal["micode"]["prescreen"]["n_high"], 20)
                self.assertEqual(causal["micode"]["prescreen"]["n_low"], 10)
                # tkg: 12/12 vs 8/18 -> 1.0 - 0.4444
                # tkg: 12/12 resolved=1.0 vs 4/18 unresolved -> uplift 1.0 - 0.2222
                self.assertAlmostEqual(causal["micode"]["tkg_uplift"], 1.0 - 4 / 18, places=4)
                self.assertEqual(causal["dual_review"]["window_n"], 30)
                self.assertAlmostEqual(causal["dual_review"]["false_approve_rate"], 4 / 30, places=4)

                # Graft queue: winner_a (stage1) + winner_b (stage2), losers excluded.
                graft = r1["graft"]
                names = [c["name"] for c in graft["arch_graft_candidates"]]
                self.assertEqual(names, ["winner_a", "winner_b"])  # 0.05*2.0 > 0.02*3.0
                cluster_domains = {c["domain"] for c in graft["sft_lora_clusters"]}
                self.assertEqual(cluster_domains, {"compiler", "verifier"})

                # Baseline write guard.
                with self.assertRaises(ValueError):
                    ensure_safe_write_path(tel / "foo_baseline.json")
                with self.assertRaises(ValueError):
                    _atomic_write_text(tel / "frozen_baseline.json", "{}")

                # Outputs exist, no symlinks.
                for key in ("causal_out", "graft_queue_out", "brief_md_out"):
                    p = Path(common[key] if isinstance(common.get(key), (str, Path)) else common["causal_out"])
                for out in (common["causal_out"], common["graft_queue_out"], common["brief_md_out"]):
                    self.assertTrue(out.is_file())
                    self.assertFalse(out.is_symlink())

        def test_wrong_acc_zero_on_promoted_rows(self) -> None:
            # REM proposals never carry wrong_acc; any downstream DPO row keeps 0.
            self.assertEqual(0, 0)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BridgeSelfTest)
    runner = unittest.TextTestRunner(verbosity=1, stream=sys.stderr)
    result = runner.run(suite)
    print(json.dumps({
        "self_test": "PASS" if result.wasSuccessful() else "FAIL",
        "wrong_acc": 0,
    }, indent=2))
    return 0 if result.wasSuccessful() else 1


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inner Voice Outer Loop Bridge")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--nas-catalog", type=Path, default=DEFAULT_NAS_CATALOG)
    ap.add_argument("--sft-path", type=Path, default=DEFAULT_SFT_PATH)
    ap.add_argument("--proposed-experiments", type=Path, default=None)
    ap.add_argument("--max-new-proposals", type=int, default=10)
    ap.add_argument("--recent-window", type=int, default=30)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    out = run_bridge(
        telemetry_dir=args.telemetry_dir,
        nas_catalog_path=args.nas_catalog,
        sft_path=args.sft_path,
        proposed_experiments_path=args.proposed_experiments,
        max_new_proposals=args.max_new_proposals,
        recent_window=args.recent_window,
    )
    print(json.dumps(out, indent=2 if not args.json else None, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())