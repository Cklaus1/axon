#!/usr/bin/env python3
"""Unified Automatic RSI Lessons, Failures & Opportunities Ledger.

Maintains two synchronized artifacts under `/var/lib/axon-forge/telemetry/` (or a custom
`telemetry_dir` for isolated tests):

1. Append-only structured JSONL (`rsi_lessons_ledger.jsonl`, schema `axon.rsi.lesson/1`):
   `{schema, ts, loop, cycle_id, outcome, what_changed, metrics, failure_root_cause,
     lesson_rule, opportunities, promoted, artifact_sha, occurrences}`
2. Auto-rendered human-readable Markdown (`RSI_LESSONS_AND_OPPORTUNITIES.md`) using
   Eastern Time (America/New_York) display timestamps, grouped into:
   - (1) Recent Wins & Promotions
   - (2) Failures & Exact Root Causes ("Why") (deduplicated with `occurrences` count)
   - (3) Distilled Engineering Rules (deduplicated with `occurrences` count)
   - (4) Ranked Open Opportunities

All public recording entrypoints are fail-soft by default and render Markdown atomically
via temporary file + `os.replace`, ensuring an RSI loop is never disrupted by telemetry I/O.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo

    ET_TZ: dt.tzinfo = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback when tzdata unavailable
    ET_TZ = dt.timezone(dt.timedelta(hours=-5), name="EST")

SCHEMA_RSI_LESSON = "axon.rsi.lesson/1"
VALID_OUTCOMES = ("WIN", "NEUTRAL", "FAIL", "DEFERRED")

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_LEDGER_FILENAME = "rsi_lessons_ledger.jsonl"
DEFAULT_MARKDOWN_FILENAME = "RSI_LESSONS_AND_OPPORTUNITIES.md"

_PRIORITY_SCORES: dict[str, int] = {
    "P0": 100,
    "CRITICAL": 100,
    "P1": 80,
    "HIGH": 80,
    "P2": 55,
    "MEDIUM": 55,
    "MED": 55,
    "P3": 30,
    "LOW": 30,
}

_PRIORITY_CANON: dict[str, str] = {
    "P0": "P0",
    "CRITICAL": "P0",
    "P1": "P1",
    "HIGH": "P1",
    "P2": "P2",
    "MEDIUM": "P2",
    "MED": "P2",
    "P3": "P3",
    "LOW": "P3",
}


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_iso(ts_str: str | None) -> dt.datetime | None:
    if not ts_str or not isinstance(ts_str, str):
        return None
    s = ts_str.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except Exception:
        return None


def format_et_timestamp(ts_utc: str | dt.datetime | None) -> str:
    """Format a UTC ISO string or datetime into Eastern Time (`YYYY-MM-DD HH:MM EST/EDT`)."""
    if isinstance(ts_utc, dt.datetime):
        parsed = ts_utc if ts_utc.tzinfo is not None else ts_utc.replace(tzinfo=dt.timezone.utc)
    else:
        parsed = parse_utc_iso(ts_utc)
    if parsed is None:
        return str(ts_utc or "—")
    et_dt = parsed.astimezone(ET_TZ)
    tz_label = et_dt.tzname() or "ET"
    return f"{et_dt.strftime('%Y-%m-%d %H:%M')} {tz_label}"


def _norm_key(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", str(text).strip().lower())
    return cleaned.rstrip(" .;:!")


def _normalize_outcome(outcome: str | None) -> str:
    up = str(outcome or "NEUTRAL").strip().upper()
    if up in VALID_OUTCOMES:
        return up
    if up in ("OK", "PASS", "PASSED", "PROMOTED", "SUCCESS"):
        return "WIN"
    if up in ("ERROR", "FAILED", "REJECTED", "BLOCKED"):
        return "FAIL"
    if up in ("SKIPPED", "WAIT", "WATERMARK", "BUSY", "BLACKOUT"):
        return "DEFERRED"
    return "NEUTRAL"


def _normalize_opportunity(item: Any, *, default_component: str = "") -> dict[str, Any] | None:
    if item is None:
        return None
    if isinstance(item, str):
        title = item.strip()
        if not title:
            return None
        return {
            "title": title,
            "priority": "P2",
            "impact": "",
            "component": default_component,
            "detail": "",
            "status": "open",
        }
    if isinstance(item, dict):
        title = str(item.get("title") or item.get("name") or item.get("summary") or "").strip()
        if not title:
            return None
        raw_prio = str(item.get("priority") or "P2").strip().upper()
        prio = _PRIORITY_CANON.get(raw_prio, "P2")
        status = str(item.get("status") or "open").strip().lower()
        return {
            "title": title,
            "priority": prio,
            "impact": str(item.get("impact") or "").strip(),
            "component": str(item.get("component") or default_component).strip(),
            "detail": str(item.get("detail") or item.get("why") or "").strip(),
            "status": status,
        }
    return None


def _escape_md_cell(text: Any, max_len: int = 160) -> str:
    s = re.sub(r"\s+", " ", str(text if text is not None else "—")).strip()
    if not s:
        return "—"
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s.replace("|", "\\|")


def _format_metrics_brief(metrics: dict[str, Any] | None, max_items: int = 5) -> str:
    if not isinstance(metrics, dict) or not metrics:
        return "—"
    parts: list[str] = []
    for k, v in metrics.items():
        if v is None or v == "" or isinstance(v, (dict, list)):
            continue
        if isinstance(v, float):
            parts.append(f"{k}={v:.4g}")
        else:
            parts.append(f"{k}={v}")
        if len(parts) >= max_items:
            break
    return ", ".join(parts) if parts else "—"


def load_rsi_lessons(ledger_path: Path) -> list[dict[str, Any]]:
    """Read all valid `axon.rsi.lesson/1` JSONL rows (corrupt lines are skipped fail-soft)."""
    if not ledger_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with ledger_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    return rows


def aggregate_rsi_lessons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate wins, deduplicated failures, deduplicated rules, and ranked opportunities."""
    wins: list[dict[str, Any]] = []
    failures_map: dict[str, dict[str, Any]] = {}
    rules_map: dict[str, dict[str, Any]] = {}
    opps_map: dict[str, dict[str, Any]] = {}
    counts_by_outcome = {k: 0 for k in VALID_OUTCOMES}

    for row in rows:
        outcome = _normalize_outcome(row.get("outcome"))
        counts_by_outcome[outcome] = counts_by_outcome.get(outcome, 0) + 1
        ts = str(row.get("ts") or "")
        loop = str(row.get("loop") or "unknown")
        cycle_id = str(row.get("cycle_id") or "")
        what_changed = str(row.get("what_changed") or "").strip()
        metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
        failure_why = str(row.get("failure_root_cause") or "").strip()
        lesson_rule = str(row.get("lesson_rule") or "").strip()
        promoted = bool(row.get("promoted", False))
        artifact_sha = str(row.get("artifact_sha") or "").strip() or None

        if outcome == "WIN" or promoted:
            wins.append(
                {
                    "ts": ts,
                    "loop": loop,
                    "cycle_id": cycle_id,
                    "what_changed": what_changed,
                    "metrics": metrics,
                    "lesson_rule": lesson_rule,
                    "promoted": promoted,
                    "artifact_sha": artifact_sha,
                }
            )

        # Deduplicate failures & root causes while incrementing occurrences
        if outcome == "FAIL" or failure_why:
            fkey_src = failure_why or lesson_rule or what_changed or f"{loop}:unspecified_failure"
            fkey = _norm_key(fkey_src)
            if fkey:
                entry = failures_map.get(fkey)
                if entry is None:
                    failures_map[fkey] = {
                        "root_cause": failure_why or fkey_src,
                        "lesson_rule": lesson_rule,
                        "what_changed": what_changed,
                        "occurrences": 1,
                        "first_ts": ts,
                        "last_ts": ts,
                        "last_cycle_id": cycle_id,
                        "loops": [loop],
                        "outcome": outcome,
                    }
                else:
                    entry["occurrences"] += 1
                    if ts >= entry["last_ts"]:
                        entry["last_ts"] = ts
                        entry["last_cycle_id"] = cycle_id
                        if what_changed:
                            entry["what_changed"] = what_changed
                        if lesson_rule:
                            entry["lesson_rule"] = lesson_rule
                    if loop not in entry["loops"]:
                        entry["loops"].append(loop)

        # Deduplicate distilled engineering rules across all outcomes
        if lesson_rule:
            rkey = _norm_key(lesson_rule)
            if rkey:
                rentry = rules_map.get(rkey)
                if rentry is None:
                    rules_map[rkey] = {
                        "rule": lesson_rule,
                        "occurrences": 1,
                        "first_ts": ts,
                        "last_ts": ts,
                        "loops": [loop],
                        "outcomes": [outcome],
                    }
                else:
                    rentry["occurrences"] += 1
                    if ts >= rentry["last_ts"]:
                        rentry["last_ts"] = ts
                    if loop not in rentry["loops"]:
                        rentry["loops"].append(loop)
                    if outcome not in rentry["outcomes"]:
                        rentry["outcomes"].append(outcome)

        # Deduplicate & rank opportunities
        raw_opps = row.get("opportunities") or []
        if isinstance(raw_opps, list):
            for raw_o in raw_opps:
                norm_o = _normalize_opportunity(raw_o, default_component=loop)
                if norm_o is None:
                    continue
                okey = _norm_key(norm_o["title"])
                if not okey:
                    continue
                oentry = opps_map.get(okey)
                prio_score = _PRIORITY_SCORES.get(norm_o["priority"], 55)
                if oentry is None:
                    opps_map[okey] = {
                        "title": norm_o["title"],
                        "priority": norm_o["priority"],
                        "priority_score": prio_score,
                        "impact": norm_o["impact"],
                        "component": norm_o["component"] or loop,
                        "detail": norm_o["detail"],
                        "status": norm_o["status"],
                        "occurrences": 1,
                        "first_ts": ts,
                        "last_ts": ts,
                        "loops": [loop],
                    }
                else:
                    oentry["occurrences"] += 1
                    if prio_score > oentry["priority_score"]:
                        oentry["priority"] = norm_o["priority"]
                        oentry["priority_score"] = prio_score
                    if ts >= oentry["last_ts"]:
                        oentry["last_ts"] = ts
                        if norm_o["status"]:
                            oentry["status"] = norm_o["status"]
                        if norm_o["impact"]:
                            oentry["impact"] = norm_o["impact"]
                        if norm_o["detail"]:
                            oentry["detail"] = norm_o["detail"]
                    if loop not in oentry["loops"]:
                        oentry["loops"].append(loop)

    wins_sorted = sorted(wins, key=lambda x: x["ts"], reverse=True)
    failures_sorted = sorted(
        failures_map.values(),
        key=lambda x: (x["occurrences"], x["last_ts"]),
        reverse=True,
    )
    rules_sorted = sorted(
        rules_map.values(),
        key=lambda x: (x["occurrences"], x["last_ts"]),
        reverse=True,
    )

    open_opps: list[dict[str, Any]] = []
    for o in opps_map.values():
        if o["status"] in ("resolved", "done", "closed"):
            continue
        rank_score = o["priority_score"] + min(25, (o["occurrences"] - 1) * 5)
        o_copy = dict(o)
        o_copy["rank_score"] = rank_score
        open_opps.append(o_copy)
    open_opps.sort(
        key=lambda x: (x["rank_score"], x["occurrences"], x["last_ts"], x["title"]),
        reverse=True,
    )

    return {
        "total_records": len(rows),
        "counts_by_outcome": counts_by_outcome,
        "wins": wins_sorted,
        "failures": failures_sorted,
        "rules": rules_sorted,
        "opportunities": open_opps,
    }


def render_rsi_lessons_markdown(
    rows: list[dict[str, Any]],
    markdown_path: Path | None = None,
    *,
    now_utc: dt.datetime | None = None,
    max_recent_wins: int = 25,
) -> str:
    """Render human-readable ET-timestamped Markdown and atomically write if `markdown_path` is set."""
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    agg = aggregate_rsi_lessons(rows)
    counts = agg["counts_by_outcome"]

    lines: list[str] = [
        "# Axon RSI Lessons, Failures & Open Opportunities",
        "",
        f"- **Updated (ET):** `{format_et_timestamp(now)}`",
        f"- **Schema:** `{SCHEMA_RSI_LESSON}`",
        (
            f"- **Ledger Totals:** `{agg['total_records']}` events "
            f"(WIN: `{counts['WIN']}`, NEUTRAL: `{counts['NEUTRAL']}`, "
            f"FAIL: `{counts['FAIL']}`, DEFERRED: `{counts['DEFERRED']}`)"
        ),
        (
            f"- **Deduplicated Knowledge:** `{len(agg['failures'])}` unique failure causes | "
            f"`{len(agg['rules'])}` distilled rules | `{len(agg['opportunities'])}` open opportunities"
        ),
        "",
        "## 1. Recent Wins & Promotions",
        "",
    ]

    recent_wins = agg["wins"][:max_recent_wins]
    if recent_wins:
        lines.extend(
            [
                "| Time (ET) | Loop | What Changed | Key Metrics | Promoted | Artifact SHA |",
                "| --- | --- | --- | --- | :---: | --- |",
            ]
        )
        for w in recent_wins:
            sha_disp = f"`{w['artifact_sha'][:12]}`" if w["artifact_sha"] else "—"
            prom_disp = "YES" if w["promoted"] else "no"
            lines.append(
                f"| {format_et_timestamp(w['ts'])} | `{_escape_md_cell(w['loop'], 32)}` | "
                f"{_escape_md_cell(w['what_changed'], 120)} | "
                f"{_escape_md_cell(_format_metrics_brief(w['metrics']), 100)} | "
                f"{prom_disp} | {sha_disp} |"
            )
    else:
        lines.append("_No wins recorded yet._")

    lines.extend(["", "## 2. Failures & Exact Root Causes (\"Why\")", ""])
    if agg["failures"]:
        lines.extend(
            [
                "| Occurrences | Last Seen (ET) | Loops | Exact Root Cause (\"Why\") | Distilled Mitigation / Rule |",
                "| ---: | --- | --- | --- | --- |",
            ]
        )
        for f in agg["failures"]:
            loops_disp = ", ".join(f"`{lp}`" for lp in f["loops"])
            lines.append(
                f"| `×{f['occurrences']}` | {format_et_timestamp(f['last_ts'])} | {loops_disp} | "
                f"{_escape_md_cell(f['root_cause'], 160)} | "
                f"{_escape_md_cell(f['lesson_rule'] or f['what_changed'], 140)} |"
            )
    else:
        lines.append("_No failures recorded._")

    lines.extend(["", "## 3. Distilled Engineering Rules (Deduplicated)", ""])
    if agg["rules"]:
        for idx, r in enumerate(agg["rules"], start=1):
            loops_disp = ", ".join(r["loops"])
            outcomes_disp = "/".join(r["outcomes"])
            lines.append(
                f"{idx}. **[×{r['occurrences']} | {outcomes_disp} | {loops_disp} | "
                f"last {format_et_timestamp(r['last_ts'])}]** {r['rule']}"
            )
    else:
        lines.append("_No engineering rules distilled yet._")

    lines.extend(["", "## 4. Ranked Open Opportunities", ""])
    if agg["opportunities"]:
        lines.extend(
            [
                "| Rank | Priority | Score | Seen | Component | Opportunity | Expected Impact / Next Action |",
                "| ---: | :---: | ---: | ---: | --- | --- | --- |",
            ]
        )
        for idx, o in enumerate(agg["opportunities"], start=1):
            impact_detail = " — ".join(p for p in (o["impact"], o["detail"]) if p) or "—"
            lines.append(
                f"| {idx} | **{o['priority']}** | {o['rank_score']} | `×{o['occurrences']}` | "
                f"`{_escape_md_cell(o['component'], 36)}` | "
                f"{_escape_md_cell(o['title'], 110)} | "
                f"{_escape_md_cell(impact_detail, 140)} |"
            )
    else:
        lines.append("_No open opportunities queued._")

    lines.append("")
    md_text = "\n".join(lines)

    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = markdown_path.parent / f".{markdown_path.name}.tmp.{os.getpid()}.{time.time_ns()}"
        tmp_path.write_text(md_text, encoding="utf-8")
        os.replace(str(tmp_path), str(markdown_path))

    return md_text


def record_rsi_cycle_lesson(
    *,
    loop: str,
    cycle_id: str,
    outcome: str,
    what_changed: str,
    metrics: dict[str, Any] | None = None,
    failure_root_cause: str | None = None,
    lesson_rule: str = "",
    opportunities: list[Any] | None = None,
    promoted: bool = False,
    artifact_sha: str | None = None,
    ts: str | None = None,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    ledger_path: Path | None = None,
    markdown_path: Path | None = None,
    fail_soft: bool = True,
) -> dict[str, Any]:
    """Append a structured `axon.rsi.lesson/1` record and atomically render Markdown.

    Deduplicates repeated identical failure root causes and engineering rules while
    tracking exact `occurrences` counts so `RSI_LESSONS_AND_OPPORTUNITIES.md` stays crisp.
    """
    try:
        tdir = Path(telemetry_dir)
        lp = Path(ledger_path) if ledger_path is not None else (tdir / DEFAULT_LEDGER_FILENAME)
        mp = Path(markdown_path) if markdown_path is not None else (tdir / DEFAULT_MARKDOWN_FILENAME)

        existing = load_rsi_lessons(lp)
        norm_outcome = _normalize_outcome(outcome)
        clean_failure = (str(failure_root_cause).strip() or None) if failure_root_cause is not None else None
        clean_rule = str(lesson_rule or "").strip()

        norm_opps: list[dict[str, Any]] = []
        for raw_o in opportunities or []:
            no = _normalize_opportunity(raw_o, default_component=loop)
            if no is not None:
                norm_opps.append(no)

        # Compute cumulative occurrences for identical failure root cause / engineering rule
        failure_key = _norm_key(clean_failure)
        rule_key = _norm_key(clean_rule)

        prior_failure_occ = 0
        prior_rule_occ = 0
        for row in existing:
            if failure_key and _norm_key(row.get("failure_root_cause")) == failure_key:
                prior_failure_occ += 1
            if rule_key and _norm_key(row.get("lesson_rule")) == rule_key:
                prior_rule_occ += 1

        failure_occ = (prior_failure_occ + 1) if failure_key else 0
        rule_occ = (prior_rule_occ + 1) if rule_key else 0
        effective_occ = failure_occ if failure_key else (rule_occ if rule_key else 1)

        record: dict[str, Any] = {
            "schema": SCHEMA_RSI_LESSON,
            "ts": str(ts or utc_now_iso()),
            "loop": str(loop),
            "cycle_id": str(cycle_id),
            "outcome": norm_outcome,
            "what_changed": str(what_changed).strip(),
            "metrics": dict(metrics or {}),
            "failure_root_cause": clean_failure,
            "lesson_rule": clean_rule,
            "opportunities": norm_opps,
            "promoted": bool(promoted),
            "artifact_sha": (str(artifact_sha).strip() or None) if artifact_sha else None,
            "occurrences": effective_occ,
        }

        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

        all_rows = existing + [record]
        render_rsi_lessons_markdown(all_rows, mp)

        return {
            "ok": True,
            "record": record,
            "occurrences": effective_occ,
            "failure_occurrences": failure_occ,
            "rule_occurrences": rule_occ,
            "ledger_path": str(lp),
            "markdown_path": str(mp),
        }
    except Exception as exc:
        if not fail_soft:
            raise
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Automatic Loop Extractors (Loopgate RSI, Looped-Qwen3.8 v5, Auto-Upgrade)
# ---------------------------------------------------------------------------


def record_loopgate_rsi_cycle(
    rec: dict[str, Any],
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
) -> dict[str, Any]:
    """Fail-soft extractor for `loopgate_rsi_runner.py` fast/nightly cycle records."""
    try:
        mode = str(rec.get("mode") or "fast")
        status = str(rec.get("status") or "ok")
        cycle_id = str(rec.get("cycle_id") or f"loopgate-{mode}-{utc_now_iso()}")
        ts = str(rec.get("ts") or utc_now_iso())
        learning = rec.get("learning") if isinstance(rec.get("learning"), dict) else {}
        errors = [str(e) for e in (rec.get("errors") or []) if e]
        lora_skip = rec.get("lora_skip_reason")
        promoted = bool(learning.get("promoted", False))
        brier_delta = learning.get("brier_delta")
        ece_delta = learning.get("ece_delta")
        wrong_acc = learning.get("wrong_acc")
        artifact_sha = learning.get("adapter_sha256") or None
        kpis = rec.get("health_kpis") if isinstance(rec.get("health_kpis"), dict) else {}
        diag = rec.get("diagnostics") if isinstance(rec.get("diagnostics"), dict) else {}
        diag_issues = [str(x) for x in (diag.get("issues") or [])]

        opportunities: list[dict[str, Any]] = []
        truncs = kpis.get("max_tokens_truncations")
        if (isinstance(truncs, (int, float)) and truncs > 10) or any(
            "max_tokens_truncations" in iss for iss in diag_issues
        ):
            opportunities.append(
                {
                    "title": "Reduce max_tokens_truncations in Loopgate sessions",
                    "priority": "P1",
                    "component": "loopgate_rsi",
                    "impact": f"Eliminate {truncs if truncs is not None else '>10'} truncated turns/window & unlock clean DAPO pairs",
                    "detail": "Raise max_tokens budget or tighten latent thought compression on truncating routes",
                }
            )
        null_pct = kpis.get("upstream_model_null_pct")
        if (isinstance(null_pct, (int, float)) and null_pct > 20.0) or any(
            "upstream_model_null_pct" in iss for iss in diag_issues
        ):
            opportunities.append(
                {
                    "title": "Fix upstream_model_null_pct attribution in Loopgate capture",
                    "priority": "P2",
                    "component": "loopgate_capture",
                    "impact": f"Restore per-model routing visibility (null rate={null_pct}%)",
                    "detail": "Ensure model header/response metadata is persisted before capture flush",
                }
            )

        failure_why: str | None = None
        lesson_rule = ""
        outcome = "NEUTRAL"

        if status == "error" or errors:
            outcome = "FAIL"
            joined_err = "; ".join(errors[:3]) or f"cycle_status={status}"
            if "out of memory" in joined_err.lower() or "oom" in joined_err.lower():
                failure_why = f"GPU 0 OOM during loopgate_{mode}: {joined_err[:200]}"
                lesson_rule = "Check GPU 0 free VRAM via dynamic guard and keep_loaded=False before LoRA/RLCD training"
                opportunities.append(
                    {
                        "title": "Tighten GPU 0 VRAM guard before WeightLab LoRA training",
                        "priority": "P0",
                        "component": "loopgate_rsi",
                        "impact": "Prevent CUDA OOM failures during fast/nightly RSI",
                        "detail": joined_err[:160],
                    }
                )
            else:
                failure_why = f"loopgate_{mode} stage error: {joined_err[:220]}"
                lesson_rule = "Isolate failing pipeline stage errors without corrupting active adapter watermark"
        elif status in ("skipped_blackout", "skipped_gpu0_busy", "deferred_gpu0_busy", "skipped_lock_held"):
            outcome = "DEFERRED"
            failure_why = f"Deferred ({status}): {lora_skip or 'guard active'}"
            lesson_rule = "Defer GPU training cleanly when GPU 0 busy guard or lock is active"
        elif promoted:
            outcome = "WIN"
            lesson_rule = (
                "Promote RLCD/LoRA adapters only when Brier/ECE improve and WrongAcc == 0 canary gate passes"
            )
        elif (
            isinstance(brier_delta, (int, float))
            and brier_delta < -0.005
            and int(wrong_acc or 0) == 0
        ):
            outcome = "WIN"
            lesson_rule = "RLCD temperature/bias calibration improves calibration Brier/ECE with zero regression"
        elif rec.get("lora_triggered") and not promoted:
            gate_reasons = (rec.get("gates") or {}).get("promotion_reasons") or []
            outcome = "FAIL" if int(wrong_acc or 0) > 0 else "NEUTRAL"
            failure_why = f"LoRA candidate rejected by promotion gate: {', '.join(gate_reasons) or 'no gain'}"
            lesson_rule = "Reject adapters that fail WrongAcc == 0 or calibration improvement gates"
        elif lora_skip:
            outcome = "DEFERRED" if "busy" in str(lora_skip) or "blackout" in str(lora_skip) else "NEUTRAL"
            lesson_rule = "Watermark-gated LoRA prevents overfitting on low-volume windows"

        what_changed = f"loopgate_rsi --mode {mode} (status={status}, lora_triggered={bool(rec.get('lora_triggered'))})"
        if lora_skip:
            what_changed += f" [lora_skip={lora_skip}]"

        metrics = {
            "brier_delta": brier_delta,
            "ece_delta": ece_delta,
            "wrong_acc": wrong_acc,
            "new_outcomes": (rec.get("data_funnel") or {}).get("new_outcomes_since_last_lora"),
            "max_tokens_truncations": truncs,
            "lora_skip_reason": lora_skip,
        }
        return record_rsi_cycle_lesson(
            loop=f"loopgate_rsi_{mode}",
            cycle_id=cycle_id,
            outcome=outcome,
            what_changed=what_changed,
            metrics=metrics,
            failure_root_cause=failure_why,
            lesson_rule=lesson_rule,
            opportunities=opportunities,
            promoted=promoted,
            artifact_sha=artifact_sha,
            ts=ts,
            telemetry_dir=telemetry_dir,
            fail_soft=True,
        )
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def record_looped_coder_cycle(
    rec: dict[str, Any],
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
) -> dict[str, Any]:
    """Fail-soft extractor for `rsi_looped_nightly.py` (3h watermark & E2E v5 cycles)."""
    try:
        event = str(rec.get("event") or "cycle")
        status = str(rec.get("status") or "ok")
        cycle_id = str(rec.get("cycle_id") or f"looped-v5-{utc_now_iso()}")
        ts = str(rec.get("ts") or utc_now_iso())
        promoted = bool(rec.get("promoted", False))
        gate_passed = rec.get("gate_passed")
        gate_reasons = [str(r) for r in (rec.get("gate_reasons") or []) if r]
        eval_m = rec.get("eval_metrics") if isinstance(rec.get("eval_metrics"), dict) else {}
        mining = rec.get("mining") if isinstance(rec.get("mining"), dict) else {}
        promo_man = rec.get("promotion_manifest") if isinstance(rec.get("promotion_manifest"), dict) else {}
        artifact_sha = promo_man.get("adapter_sha256") or None
        repo_bank = rec.get("repo_bank") if isinstance(rec.get("repo_bank"), dict) else {}

        opportunities: list[dict[str, Any]] = []
        if repo_bank.get("skipped") and "torch" in str(repo_bank.get("skipped")).lower():
            opportunities.append(
                {
                    "title": "Enable torch-free or container-backed repo_mem bank refresh in 3h RSI",
                    "priority": "P2",
                    "component": "looped_coder_v5",
                    "impact": "Keep 512-symbol axon_repo_mem_bank.safetensors fresh on every 3h cycle",
                    "detail": f"Host Python skipped repo_bank refresh: {repo_bank.get('skipped')}",
                }
            )
        sources = mining.get("sources") if isinstance(mining.get("sources"), dict) else {}
        if int(sources.get("superopt_wins", 0) or 0) == 0:
            opportunities.append(
                {
                    "title": "Run axon-superopt export-dapo to feed verified 3x-6x wins into Qwen3.8 v5 RSI",
                    "priority": "P1",
                    "component": "axon_superopt",
                    "impact": "Train Qwen3.8 v5 to emit branchless/SIMD C kernels on attempt 1",
                    "detail": "Export verified WrongAcc==0 superopt lockfile wins to superopt_wins_dapo.jsonl",
                }
            )

        nll_delta: float | None = None
        if (
            eval_m.get("incumbent_coding_nll") is not None
            and eval_m.get("candidate_coding_nll") is not None
        ):
            nll_delta = round(
                float(eval_m["candidate_coding_nll"]) - float(eval_m["incumbent_coding_nll"]), 4
            )
        pass_delta: float | None = None
        if (
            eval_m.get("incumbent_pass_at_1") is not None
            and eval_m.get("candidate_pass_at_1") is not None
        ):
            pass_delta = round(
                float(eval_m["candidate_pass_at_1"]) - float(eval_m["incumbent_pass_at_1"]), 4
            )

        failure_why: str | None = None
        lesson_rule = ""
        outcome = "NEUTRAL"

        if status.startswith("failed_stage"):
            outcome = "FAIL"
            failed_stage = rec.get("failed_stage") or status
            failure_why = f"Looped-Qwen3.8 v5 E2E pipeline halted at {failed_stage}"
            lesson_rule = "Halt E2E v5 RSI on first stage failure without mutating active symlink"
        elif status in ("deferred_gpu0_busy", "skipped_watermark"):
            outcome = "DEFERRED"
            failure_why = str(rec.get("reason") or status)
            lesson_rule = "Respect dynamic GPU 0 busy guard and pair-delta watermark before v5 training"
        elif promoted:
            outcome = "WIN"
            lesson_rule = (
                "Promote Looped-Qwen3.8 v5 adapter atomically only after WrongAcc==0, Direct parity 100%, "
                "and frozen Suite A/B/C/D floors pass"
            )
        elif gate_passed is False or status == "rejected_gate":
            outcome = "FAIL"
            failure_why = f"Looped-Qwen3.8 v5 promotion gate rejected candidate: {', '.join(gate_reasons) or 'gate_failed'}"
            lesson_rule = "Never promote looped adapter candidate when any frozen Suite A/B/C/D or WrongAcc gate fails"
        elif gate_passed is True and not eval_m.get("simulated_dry_run"):
            outcome = "WIN"
            lesson_rule = "Curated DAPO/RLVR refinement passed strict zero-regression gate"
        else:
            outcome = "NEUTRAL"
            lesson_rule = "Mined failure-recovery pairs stored cleanly for next watermark-triggered GPU refinement"

        metrics = {
            "suite_a_pass": eval_m.get("suite_a_pass"),
            "suite_c_acc": eval_m.get("suite_c_acc"),
            "suite_d_pass": eval_m.get("suite_d_pass"),
            "direct_parity": eval_m.get("direct_parity"),
            "wrong_acc": eval_m.get("wrong_acc"),
            "coding_nll_delta": nll_delta,
            "pass_at_1_delta": pass_delta,
            "mined_pairs": mining.get("deduped_curated_pairs"),
            "superopt_wins_mined": sources.get("superopt_wins", 0),
        }

        what_changed = f"{event} ({status}, mined={mining.get('deduped_curated_pairs', 0)}, superopt={sources.get('superopt_wins', 0)})"
        return record_rsi_cycle_lesson(
            loop="looped_coder_v5",
            cycle_id=cycle_id,
            outcome=outcome,
            what_changed=what_changed,
            metrics=metrics,
            failure_root_cause=failure_why,
            lesson_rule=lesson_rule,
            opportunities=opportunities,
            promoted=promoted,
            artifact_sha=artifact_sha,
            ts=ts,
            telemetry_dir=telemetry_dir,
            fail_soft=True,
        )
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def record_auto_upgrade_run(
    record: dict[str, Any],
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
) -> list[dict[str, Any]]:
    """Fail-soft extractor for `ecosystem_auto_upgrade.py` component upgrade outcomes."""
    results: list[dict[str, Any]] = []
    try:
        mode = str(record.get("mode") or "dry_run")
        if mode != "apply":
            return results
        ts = str(record.get("finished_utc") or record.get("started_utc") or utc_now_iso())
        comps = record.get("components") or []
        for comp in comps:
            if not isinstance(comp, dict):
                continue
            name = str(comp.get("component") or comp.get("name") or "unknown")
            status = str(comp.get("status") or "")
            head = str(comp.get("head") or "")
            detail = str(comp.get("detail") or "").strip()
            wall_ms = comp.get("wall_ms")

            # Skip silent no-op up_to_date checks to avoid ledger bloat
            if status in ("up_to_date", "skipped_blackout", "dry_run_would_upgrade"):
                continue

            cycle_id = f"auto-upgrade-{name}-{head[:8] or 'none'}-{ts.replace(':', '').replace('-', '')}"
            if status in ("deployed", "pin_ready"):
                res = record_rsi_cycle_lesson(
                    loop="auto_upgrade",
                    cycle_id=cycle_id,
                    outcome="WIN",
                    what_changed=f"{name} {status}: {detail or 'upgraded'}",
                    metrics={"component": name, "status": status, "wall_ms": wall_ms},
                    failure_root_cause=None,
                    lesson_rule="SHA-driven safety-gated auto-upgrade deploys verified components with rollback safety",
                    opportunities=[],
                    promoted=True,
                    artifact_sha=head or None,
                    ts=ts,
                    telemetry_dir=telemetry_dir,
                    fail_soft=True,
                )
                results.append(res)
            elif status.startswith("failed") or status == "error":
                opps: list[dict[str, Any]] = []
                rule = "Roll back failed component upgrades immediately and fix root cause before next timer tick"
                if "read-only file system" in detail.lower() and "/usr/local/bin" in detail:
                    rule = "systemd ProtectSystem=full mounts /usr read-only; add ReadWritePaths=/usr/local/bin for binary installers"
                    opps.append(
                        {
                            "title": f"Add ReadWritePaths=/usr/local/bin to axon-auto-upgrade.service ({name})",
                            "priority": "P0",
                            "component": f"auto_upgrade:{name}",
                            "impact": f"Unblock automated {name} binary upgrades",
                            "detail": detail[:180],
                        }
                    )
                elif "safe.directory" in detail.lower():
                    rule = "Configure git safe.directory for root-run systemd services operating on user-owned repos"
                    opps.append(
                        {
                            "title": f"Add git safe.directory for root auto-upgrade smoke tests ({name})",
                            "priority": "P1",
                            "component": f"auto_upgrade:{name}",
                            "impact": f"Unblock {name} smoke-test gate in axon-auto-upgrade.service",
                            "detail": detail[:180],
                        }
                    )
                elif "oracle failed" in detail.lower() or "wrongacc" in detail.lower():
                    rule = "Keep WrongAcc == 0 compiler oracle hard-blocking auto-upgrade deploys and auto-rolling back"
                    opps.append(
                        {
                            "title": f"Investigate and fix {name} 1-bench oracle WrongAcc regression",
                            "priority": "P0",
                            "component": f"auto_upgrade:{name}",
                            "impact": "Restore zero-WrongAcc compiler auto-deploy",
                            "detail": detail[:180],
                        }
                    )
                else:
                    opps.append(
                        {
                            "title": f"Fix auto-upgrade {status} for {name}",
                            "priority": "P1",
                            "component": f"auto_upgrade:{name}",
                            "impact": f"Restore automated deploys for {name}",
                            "detail": detail[:180],
                        }
                    )
                res = record_rsi_cycle_lesson(
                    loop="auto_upgrade",
                    cycle_id=cycle_id,
                    outcome="FAIL",
                    what_changed=f"{name} {status}",
                    metrics={"component": name, "status": status, "wall_ms": wall_ms},
                    failure_root_cause=f"{name} ({status}): {detail[:240]}",
                    lesson_rule=rule,
                    opportunities=opps,
                    promoted=False,
                    artifact_sha=head or None,
                    ts=ts,
                    telemetry_dir=telemetry_dir,
                    fail_soft=True,
                )
                results.append(res)
            elif status in ("skipped_not_built", "skipped_not_eligible"):
                opps = []
                if "library_sha256 mismatch" in detail.lower():
                    opps.append(
                        {
                            "title": f"Rebuild/re-pin native library_sha256 for {name}",
                            "priority": "P1",
                            "component": f"auto_upgrade:{name}",
                            "impact": f"Allow {name} auto-upgrade to deploy latest CERE executor",
                            "detail": detail[:180],
                        }
                    )
                res = record_rsi_cycle_lesson(
                    loop="auto_upgrade",
                    cycle_id=cycle_id,
                    outcome="DEFERRED",
                    what_changed=f"{name} {status}",
                    metrics={"component": name, "status": status, "wall_ms": wall_ms},
                    failure_root_cause=f"{name} ({status}): {detail[:240]}",
                    lesson_rule="Verify built artifact SHA pin matches deployed target before restarting GPU serving",
                    opportunities=opps,
                    promoted=False,
                    artifact_sha=head or None,
                    ts=ts,
                    telemetry_dir=telemetry_dir,
                    fail_soft=True,
                )
                results.append(res)
    except Exception as exc:
        results.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return results


# ---------------------------------------------------------------------------
# Verified Session Baseline Seeder (Idempotent)
# ---------------------------------------------------------------------------


def verified_session_seed_entries() -> list[dict[str, Any]]:
    """Curated, empirically verified lessons from the Axon v2->v5, ROI 1-5 & health sweep sessions."""
    return [
        {
            "ts": "2026-12-04T08:54:00Z",
            "loop": "ablation_v2_v5",
            "cycle_id": "seed-v5-p1-silent-thought-win",
            "outcome": "WIN",
            "what_changed": "Looped-Qwen3.8 v5-P1 Silent Thought (2-step latent feedback loop)",
            "metrics": {
                "v4_base_pref_acc": 0.1739,
                "p1_1step_pref_acc": 0.4783,
                "p1_2step_pref_acc": 0.6087,
                "margin_delta": 1.1129,
                "direct_kl": 0.0678,
                "wrong_acc": 0,
            },
            "failure_root_cause": None,
            "lesson_rule": "2-step latent feedback (v5-P1 Silent Thought) delivers the largest coding preference jump (+43.5 pts pref_acc) while holding Direct KL <= 0.068 and WrongAcc == 0",
            "opportunities": [],
            "promoted": True,
            "artifact_sha": "5db6eb61c8ed5f3a47e892d81995ff0a7c674c6e",
        },
        {
            "ts": "2026-12-04T08:55:00Z",
            "loop": "ablation_v2_v5",
            "cycle_id": "seed-v5-naive-repo-mem-regression",
            "outcome": "FAIL",
            "what_changed": "Initial v5_combined with un-gated softmax repo_mem regressed below p1_latent_fb_2step",
            "metrics": {
                "p1_2step_pref_acc": 0.5769,
                "v5_combined_pref_acc": 0.5385,
                "p1_2step_margin": 0.0791,
                "v5_combined_margin": -0.0234,
            },
            "failure_root_cause": "Un-gated softmax over 512-symbol repo_mem bank forced attention weights to sum to 1.0 even on general/non-repo prompts, injecting noisy symbol embeddings into the residual stream",
            "lesson_rule": "Always pair external memory cross-attention (repo_mem) with a learned null-sink logit and cosine similarity threshold (cos_tau >= 0.25-0.45) so non-matching prompts abstain cleanly",
            "opportunities": [],
            "promoted": False,
            "artifact_sha": "5db6eb61c8ed5f3a47e892d81995ff0a7c674c6e",
        },
        {
            "ts": "2026-12-04T13:23:00Z",
            "loop": "looped_coder_v5",
            "cycle_id": "seed-roi2-null-sink-repo-mem-win",
            "outcome": "WIN",
            "what_changed": "ROI #2 Null-Sink + cos_tau gated repo_mem in looped-qwen38-coder-v5-roi",
            "metrics": {
                "v5_combined_pref_acc": 0.6087,
                "v5_combined_margin": 0.2374,
                "p1_2step_margin": 0.1739,
                "sink_logit": 1.453,
                "cos_tau": 0.25,
                "direct_kl": 0.0689,
                "wrong_acc": 0,
            },
            "failure_root_cause": None,
            "lesson_rule": "Always pair external memory cross-attention (repo_mem) with a learned null-sink logit and cosine similarity threshold (cos_tau >= 0.25-0.45) so non-matching prompts abstain cleanly",
            "opportunities": [],
            "promoted": True,
            "artifact_sha": "ff3ed67edfbce8fcfa9c478f0badb20545852977",
        },
        {
            "ts": "2026-12-04T13:24:00Z",
            "loop": "looped_coder_v5",
            "cycle_id": "seed-roi4-multiturn-diag-repair-win",
            "outcome": "WIN",
            "what_changed": "ROI #4 Multi-turn compiler diagnostic repair training (120 real repair turns, 10 diag codes)",
            "metrics": {
                "n_repair_recs": 120,
                "unique_diag_codes": 10,
                "repair_margin_before": -1.2136,
                "repair_margin_after": -1.2107,
                "repair_nll_delta": -0.0012,
                "wrong_acc": 0,
            },
            "failure_root_cause": None,
            "lesson_rule": "Train diag_steer on real multi-turn compiler/test failure->fix trajectories and pass X-Cere-Diag-Code on retries so loop passes target the exact error class",
            "opportunities": [
                {
                    "title": "Expand multi-turn repair dataset with verified axon-superopt counterexample->fix pairs",
                    "priority": "P1",
                    "component": "looped_coder_v5",
                    "impact": "Lift repair_val pref_acc above 11.76% baseline with real compiler retry wins",
                    "detail": "Wire axon-superopt X-Cere-Diag-Code retries + export-dapo into rsi_looped_nightly.py",
                }
            ],
            "promoted": True,
            "artifact_sha": "ff3ed67edfbce8fcfa9c478f0badb20545852977",
        },
        {
            "ts": "2026-12-04T13:25:00Z",
            "loop": "looped_coder_v5",
            "cycle_id": "seed-roi1-3-5-skv-moe-suited-win",
            "outcome": "WIN",
            "what_changed": "ROI #1 Shared-KV calibration (155 pairs), ROI #3 Top-2-locked MoE (81.7% top-k preserved, 14.23 eff experts), ROI #5 Suite D repo-symbol benchmark",
            "metrics": {
                "skv_pref_acc": 0.6087,
                "skv_margin": 0.2374,
                "locked_topk_preserved": 0.8166,
                "eff_unique_experts_all4": 14.232,
                "moe_kl_p0_p1": 0.00105,
                "rlcd_val_acc": 0.8701,
            },
            "failure_root_cause": None,
            "lesson_rule": "Lock top-2 MoE experts across loop passes to keep routing KL ~0.001 while unlocking 14+ effective experts, and calibrate Shared-KV to cut loop VRAM/latency without quality loss",
            "opportunities": [],
            "promoted": True,
            "artifact_sha": "ff3ed67edfbce8fcfa9c478f0badb20545852977",
        },
        {
            "ts": "2026-12-04T18:30:09Z",
            "loop": "loopgate_rsi_fast",
            "cycle_id": "seed-loopgate-rlcd-3h-watermark-win",
            "outcome": "WIN",
            "what_changed": "Loopgate RLCD calibration + 3h watermark-gated consolidation with dynamic GPU 0 busy guard",
            "metrics": {
                "brier_before": 0.4060,
                "brier_after": 0.2601,
                "brier_delta": -0.1459,
                "ece_before": 0.3867,
                "ece_after": 0.0191,
                "ece_delta": -0.3676,
                "wrong_acc": 0,
            },
            "failure_root_cause": None,
            "lesson_rule": "Use dynamic GPU 0 busy guards (cere-nightly-gpu + nvidia-smi) and outcome watermarks instead of static clock blackouts to eliminate idle gaps and prevent overfitting",
            "opportunities": [
                {
                    "title": "Reduce max_tokens_truncations in Loopgate sessions",
                    "priority": "P1",
                    "component": "loopgate_rsi",
                    "impact": "28 truncations observed in 68 turns (41%); fixing recovers clean coding completions & DAPO pairs",
                    "detail": "Raise max_tokens ceiling or enforce concise reasoning budget on truncating routes",
                },
                {
                    "title": "Fix upstream_model_null_pct attribution in Loopgate capture",
                    "priority": "P2",
                    "component": "loopgate_capture",
                    "impact": "Eliminate 27.94% null-model turns for accurate per-model routing & cost attribution",
                    "detail": "Propagate resolved upstream model ID into capture JSONL before response close",
                },
            ],
            "promoted": False,
            "artifact_sha": "1ebe4d781d011b9486baf9b5dca948ddb0bdbf1d67ae5ac0ba3c2772ea47a80c",
        },
        {
            "ts": "2026-12-04T18:40:07Z",
            "loop": "auto_upgrade",
            "cycle_id": "seed-health-sweep-micode-ro-fs",
            "outcome": "FAIL",
            "what_changed": "axon-auto-upgrade.service micode binary swap failed_install",
            "metrics": {"component": "micode", "status": "failed_install", "wall_ms": 21111.59},
            "failure_root_cause": "micode (failed_install): [Errno 30] Read-only file system: '/usr/local/bin/micode.prev' under systemd ProtectSystem=full",
            "lesson_rule": "systemd ProtectSystem=full mounts /usr read-only; add ReadWritePaths=/usr/local/bin for binary installers",
            "opportunities": [
                {
                    "title": "Add ReadWritePaths=/usr/local/bin to axon-auto-upgrade.service (micode)",
                    "priority": "P0",
                    "component": "auto_upgrade:micode",
                    "impact": "Unblock automated micode binary deploys without relaxing full /usr protection",
                    "detail": "Add systemd drop-in ReadWritePaths=/usr/local/bin alongside ProtectSystem=full",
                }
            ],
            "promoted": False,
            "artifact_sha": "bab226faa835",
        },
        {
            "ts": "2026-12-04T18:40:07Z",
            "loop": "auto_upgrade",
            "cycle_id": "seed-health-sweep-loopgate-safedir",
            "outcome": "FAIL",
            "what_changed": "axon-auto-upgrade.service loopgate smoke test failed_test",
            "metrics": {"component": "loopgate", "status": "failed_test", "wall_ms": 37232.36},
            "failure_root_cause": "loopgate (failed_test): git dubious ownership error requiring git config --global --add safe.directory when run as root",
            "lesson_rule": "Configure git safe.directory for root-run systemd services operating on user-owned repos",
            "opportunities": [
                {
                    "title": "Add git safe.directory for root auto-upgrade smoke tests (loopgate)",
                    "priority": "P1",
                    "component": "auto_upgrade:loopgate",
                    "impact": "Restore green loopgate smoke tests and automated deploys",
                    "detail": "Pass -c safe.directory=* or add repo path to /root/.gitconfig",
                }
            ],
            "promoted": False,
            "artifact_sha": "fe7c86e0957b",
        },
        {
            "ts": "2026-12-04T18:40:07Z",
            "loop": "auto_upgrade",
            "cycle_id": "seed-health-sweep-axon-compiler-oracle",
            "outcome": "FAIL",
            "what_changed": "axon-auto-upgrade.service axon_compiler failed_oracle and rolled back cleanly",
            "metrics": {"component": "axon_compiler", "status": "failed_oracle", "wall_ms": 33675.74},
            "failure_root_cause": "axon_compiler (failed_oracle): 1-bench oracle failed (WrongAcc must be 0); rolled back ['axon', 'toolchains.toml']",
            "lesson_rule": "Keep WrongAcc == 0 compiler oracle hard-blocking auto-upgrade deploys and auto-rolling back",
            "opportunities": [
                {
                    "title": "Investigate and fix axon_compiler 1-bench oracle WrongAcc failure",
                    "priority": "P0",
                    "component": "auto_upgrade:axon_compiler",
                    "impact": "Unblock automated compiler upgrades while preserving WrongAcc == 0 invariant",
                    "detail": "Reproduce 1-bench oracle locally on HEAD 9b8129940a5e",
                }
            ],
            "promoted": False,
            "artifact_sha": "9b8129940a5e",
        },
        {
            "ts": "2026-12-04T18:40:07Z",
            "loop": "auto_upgrade",
            "cycle_id": "seed-health-sweep-gpu0-sha-pin",
            "outcome": "DEFERRED",
            "what_changed": "gpu0_inkling_serve skipped_not_built due to library_sha256 pin mismatch",
            "metrics": {"component": "gpu0_inkling_serve", "status": "skipped_not_built"},
            "failure_root_cause": "gpu0_inkling_serve (skipped_not_built): library_sha256 mismatch (built 1692359572c2 != pinned 3a3d2d65f9b7)",
            "lesson_rule": "Verify built artifact SHA pin matches deployed target before restarting GPU serving",
            "opportunities": [
                {
                    "title": "Rebuild/re-pin native library_sha256 for gpu0_inkling_serve",
                    "priority": "P1",
                    "component": "auto_upgrade:gpu0_inkling_serve",
                    "impact": "Align CERE native executor build hash with pinned manifest",
                    "detail": "Built 1692359572c2 vs pinned 3a3d2d65f9b7 on HEAD d06e49dad8fd",
                },
                {
                    "title": "Enable torch-free or container-backed repo_mem bank refresh in 3h RSI",
                    "priority": "P2",
                    "component": "looped_coder_v5",
                    "impact": "Avoid skipping axon_repo_mem_bank refresh on host Python without torch",
                    "detail": "Host rsi_looped_nightly logged repo_bank.skipped='No module named torch'",
                },
            ],
            "promoted": False,
            "artifact_sha": "d06e49dad8fd",
        },
    ]


def seed_verified_session_lessons(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    ledger_path: Path | None = None,
    markdown_path: Path | None = None,
) -> dict[str, Any]:
    """Idempotently seed verified session lessons (skips any `cycle_id` already present)."""
    tdir = Path(telemetry_dir)
    lp = Path(ledger_path) if ledger_path is not None else (tdir / DEFAULT_LEDGER_FILENAME)
    mp = Path(markdown_path) if markdown_path is not None else (tdir / DEFAULT_MARKDOWN_FILENAME)

    existing = load_rsi_lessons(lp)
    seen_ids = {str(r.get("cycle_id") or "") for r in existing}
    added = 0
    for entry in verified_session_seed_entries():
        if entry["cycle_id"] in seen_ids:
            continue
        res = record_rsi_cycle_lesson(
            loop=entry["loop"],
            cycle_id=entry["cycle_id"],
            outcome=entry["outcome"],
            what_changed=entry["what_changed"],
            metrics=entry["metrics"],
            failure_root_cause=entry["failure_root_cause"],
            lesson_rule=entry["lesson_rule"],
            opportunities=entry["opportunities"],
            promoted=entry["promoted"],
            artifact_sha=entry["artifact_sha"],
            ts=entry["ts"],
            telemetry_dir=tdir,
            ledger_path=lp,
            markdown_path=mp,
            fail_soft=False,
        )
        if res.get("ok"):
            added += 1
            seen_ids.add(entry["cycle_id"])

    # Always ensure Markdown exists & is freshly rendered
    all_rows = load_rsi_lessons(lp)
    render_rsi_lessons_markdown(all_rows, mp)
    return {
        "ok": True,
        "added": added,
        "total_records": len(all_rows),
        "ledger_path": str(lp),
        "markdown_path": str(mp),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Unified RSI Lessons, Failures & Opportunities Ledger")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--seed", action="store_true", help="Idempotently seed verified session lessons")
    ap.add_argument("--render", action="store_true", help="Re-render Markdown from JSONL ledger")
    ap.add_argument("--summary", action="store_true", help="Print JSON aggregation summary")
    args = ap.parse_args(argv)

    lp = args.telemetry_dir / DEFAULT_LEDGER_FILENAME
    mp = args.telemetry_dir / DEFAULT_MARKDOWN_FILENAME

    if args.seed:
        res = seed_verified_session_lessons(telemetry_dir=args.telemetry_dir, ledger_path=lp, markdown_path=mp)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.render:
        rows = load_rsi_lessons(lp)
        render_rsi_lessons_markdown(rows, mp)
        print(json.dumps({"ok": True, "rendered_rows": len(rows), "markdown_path": str(mp)}, indent=2))
        return 0
    if args.summary:
        rows = load_rsi_lessons(lp)
        agg = aggregate_rsi_lessons(rows)
        print(json.dumps(agg, indent=2, sort_keys=True))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
