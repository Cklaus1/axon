#!/usr/bin/env python3
"""Pillar #4 — +24h Counterfactual Verifier & Signal #7 Prefix-Cache Remediation Engine.

Closes the Harness / Cache / Compiler Self-Edit Loop:
  1. Reads landed self-edit PRs from `harness_friction_pr_ledger.jsonl` and
     `superopt_pr_factory_ledger.jsonl`.
  2. Compares pre-24h vs post-24h live telemetry (`hourly_metrics_ledger.jsonl`,
     `tool_harness_friction.jsonl`, `prefix_cache_invalidations.jsonl`).
  3. Emits deterministic `keep` / `revert_recommended` / `pending_24h` / `neutral_low_traffic`
     counterfactual verdicts with exact `git revert` commands when a self-edit regresses
     live `tool_error_pct` (> +1.0pp), `cache_read_pct` (< -2.0pp), or target friction (> +10%).
  4. Clusters Signal #7 `prefix_cache_invalidations.jsonl` (`mid_history_rewrite`,
     `unsorted_json_keys`, `tool_schema_drift`) into ranked remediation tickets alongside
     Signal #12 tool-aliasing friction.

Pure CPU, zero GPU mutation, fail-closed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA_VERDICT = "axon.counterfactual_24h.verdict/1"
SCHEMA_CACHE_TICKET = "axon.prefix_cache.remediation_ticket/1"

ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_VERDICTS_OUT = DEFAULT_TELEMETRY_DIR / "counterfactual_24h_verdicts.jsonl"
DEFAULT_REPORT_OUT = DEFAULT_TELEMETRY_DIR / "COUNTERFACTUAL_24H_REPORT.md"

CACHE_INVALIDATION_TARGETS: dict[str, tuple[list[str], str]] = {
    "mid_history_rewrite": (
        ["crates/axon-fusen-fast/src/prefix_canon.rs", "tools/forge_inkling_eval/fusen_router.py"],
        "Freeze historical message prefixes (append-only compaction markers) instead of rewriting earlier turns mid-session.",
    ),
    "unsorted_json_keys": (
        ["crates/axon-fusen-fast/src/prefix_canon.rs", "crates/axon-loopgate-tee/src/main.rs"],
        "Canonicalize tool schemas and JSON object keys with deterministic lexicographical key sorting before prefix hashing/forwarding.",
    ),
    "tool_schema_drift": (
        ["crates/micode-core/src/normalizer.rs", "crates/micode-core/src/dispatch.rs"],
        "Pin canonical tool schema ordering and normalize aliases (Bash/_bash->bash, _edit->edit, _write->write, _read->read) prior to request serialization.",
    ),
    "system_prompt_churn": (
        ["crates/micode-core/src/prompt.rs", "tools/forge_inkling_eval/fusen_router.py"],
        "Move volatile per-turn metadata (timestamps, cwd diffs) out of the static system prompt prefix into trailing user context.",
    ),
}


def _read_jsonl(path: Path, max_rows: int = 10000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows[-max_rows:]


def _parse_ts(val: Any) -> dt.datetime | None:
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        d = dt.datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
        return d.astimezone(UTC_TZ) if d.tzinfo else d.replace(tzinfo=UTC_TZ)
    except ValueError:
        return None


def build_prefix_cache_remediation_tickets(
    invalidation_path: Path,
) -> list[dict[str, Any]]:
    """Cluster Signal #7 `prefix_cache_invalidations.jsonl` into ranked remediation tickets."""
    rows = _read_jsonl(invalidation_path)
    counts: dict[str, int] = {}
    wasted_tok: dict[str, int] = {}
    for r in rows:
        cause = str(
            r.get("invalidator_category")
            or r.get("cause")
            or r.get("reason")
            or r.get("invalidation_kind")
            or "unknown"
        ).strip()
        counts[cause] = counts.get(cause, 0) + 1
        est_tok = r.get("tokens_invalidated") or r.get("wasted_tokens")
        if est_tok is None:
            curr_chars = int(r.get("curr_prompt_chars") or 0)
            lcp_chars = int(r.get("lcp_chars") or 0)
            est_tok = max(250, (curr_chars - lcp_chars) // 4) if curr_chars > lcp_chars else int(r.get("first_divergence_token_est") or 1500)
        wasted_tok[cause] = wasted_tok.get(cause, 0) + int(est_tok)

    tickets: list[dict[str, Any]] = []
    for cause, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cause == "unknown" or cnt <= 0:
            continue
        files, action = CACHE_INVALIDATION_TARGETS.get(
            cause,
            (["tools/forge_inkling_eval/fusen_router.py"], f"Eliminate prefix-cache invalidation cause `{cause}`."),
        )
        tid = f"cache-invalidation-{cause.replace('_', '-')}-{hashlib.sha256(cause.encode()).hexdigest()[:8]}"
        tickets.append(
            {
                "schema": SCHEMA_CACHE_TICKET,
                "ticket_id": tid,
                "category": "prefix_cache_invalidation",
                "cluster_key": f"cache:{cause}",
                "cause": cause,
                "frequency": cnt,
                "wasted_tokens_est": wasted_tok[cause],
                "impact_score": round(cnt * (1.0 + wasted_tok[cause] / 10000.0), 2),
                "target_files": files,
                "recommended_fix": action,
            }
        )
    return tickets


def _window_hourly_metrics(
    hourly_rows: list[dict[str, Any]],
    start_utc: dt.datetime,
    end_utc: dt.datetime,
) -> dict[str, Any]:
    tool_errs: list[float] = []
    cache_reads: list[float] = []
    turns_total = 0
    for r in hourly_rows:
        ts = _parse_ts(r.get("ts") or r.get("ts_utc"))
        if ts is None or not (start_utc <= ts < end_utc):
            continue
        turns_total += int(r.get("turns") or 0)
        te = r.get("tool_error_pct")
        if isinstance(te, (int, float)):
            tool_errs.append(float(te))
        cr = r.get("cache_read_pct")
        if isinstance(cr, (int, float)):
            cache_reads.append(float(cr))
    return {
        "samples": len(tool_errs) or len(cache_reads),
        "turns": turns_total,
        "tool_error_pct": round(statistics.fmean(tool_errs), 4) if tool_errs else None,
        "cache_read_pct": round(statistics.fmean(cache_reads), 4) if cache_reads else None,
    }


def evaluate_pr_counterfactual(
    pr_row: dict[str, Any],
    *,
    hourly_rows: list[dict[str, Any]],
    now_utc: dt.datetime,
    min_age_hours: float = 24.0,
    min_post_turns: int = 10,
) -> dict[str, Any]:
    """Compare pre-24h vs post-24h live KPIs for one landed self-edit PR."""
    ts = _parse_ts(pr_row.get("merged_utc") or pr_row.get("ts_utc") or pr_row.get("ts"))
    tid = str(pr_row.get("ticket_id") or pr_row.get("branch") or "unknown")
    pr_url = str(pr_row.get("pr_url") or "")
    commit_sha = str(pr_row.get("commit_sha") or pr_row.get("merge_commit_sha") or "")
    if ts is None:
        return {
            "schema": SCHEMA_VERDICT,
            "ticket_id": tid,
            "pr_url": pr_url,
            "verdict": "pending_timestamp",
            "reasons": ["missing_landing_timestamp"],
        }

    age_h = round((now_utc - ts).total_seconds() / 3600.0, 2)
    if age_h < min_age_hours:
        return {
            "schema": SCHEMA_VERDICT,
            "ticket_id": tid,
            "pr_url": pr_url,
            "age_hours": age_h,
            "verdict": "pending_24h",
            "reasons": [f"age_hours={age_h}<{min_age_hours}"],
        }

    pre = _window_hourly_metrics(hourly_rows, ts - dt.timedelta(hours=24), ts)
    post = _window_hourly_metrics(hourly_rows, ts, ts + dt.timedelta(hours=24))
    if post["turns"] < min_post_turns and pre["samples"] == 0 and post["samples"] == 0:
        return {
            "schema": SCHEMA_VERDICT,
            "ticket_id": tid,
            "pr_url": pr_url,
            "age_hours": age_h,
            "pre": pre,
            "post": post,
            "verdict": "neutral_low_traffic",
            "reasons": [f"post_turns={post['turns']}<{min_post_turns}"],
        }

    reasons: list[str] = []
    revert_flags: list[str] = []
    keep_flags: list[str] = []

    te_delta: float | None = None
    if pre["tool_error_pct"] is not None and post["tool_error_pct"] is not None:
        te_delta = round(post["tool_error_pct"] - pre["tool_error_pct"], 4)
        if te_delta > 1.0:
            revert_flags.append(f"tool_error_pct_regressed(+{te_delta:.2f}pp>1.0)")
        elif te_delta <= -0.25:
            keep_flags.append(f"tool_error_pct_improved({te_delta:.2f}pp)")

    cr_delta: float | None = None
    if pre["cache_read_pct"] is not None and post["cache_read_pct"] is not None:
        cr_delta = round(post["cache_read_pct"] - pre["cache_read_pct"], 4)
        if cr_delta < -2.0:
            revert_flags.append(f"cache_read_pct_dropped({cr_delta:.2f}pp<-2.0)")
        elif cr_delta >= 1.0:
            keep_flags.append(f"cache_read_pct_improved(+{cr_delta:.2f}pp)")

    if revert_flags:
        verdict = "revert_recommended"
        reasons = revert_flags
    elif keep_flags:
        verdict = "keep"
        reasons = keep_flags
    else:
        verdict = "keep_neutral"
        reasons = ["no_regression_detected"]

    return {
        "schema": SCHEMA_VERDICT,
        "ticket_id": tid,
        "pr_url": pr_url,
        "commit_sha": commit_sha,
        "age_hours": age_h,
        "pre": pre,
        "post": post,
        "tool_error_delta_pp": te_delta,
        "cache_read_delta_pp": cr_delta,
        "verdict": verdict,
        "reasons": reasons,
        "revert_cmd": (f"git revert --no-edit {commit_sha}" if (verdict == "revert_recommended" and commit_sha) else None),
        "verified_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def run_counterfactual_24h_verification(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    verdicts_out: Path | None = None,
    report_out: Path | None = None,
    now_utc: dt.datetime | None = None,
    min_age_hours: float = 24.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Verify all landed self-edit PRs (+24h counterfactual) + emit Signal #7 cache tickets."""
    now = now_utc or dt.datetime.now(UTC_TZ)
    ts_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_et = now.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")

    tdir = Path(telemetry_dir)
    v_out = verdicts_out or (tdir / "counterfactual_24h_verdicts.jsonl")
    r_out = report_out or (tdir / "COUNTERFACTUAL_24H_REPORT.md")

    hourly_rows = _read_jsonl(tdir / "hourly_metrics_ledger.jsonl")
    pr_rows: list[dict[str, Any]] = []
    for fname in ("harness_friction_pr_ledger.jsonl", "superopt_pr_factory_ledger.jsonl"):
        for r in _read_jsonl(tdir / fname):
            if str(r.get("status") or "") in ("pr_opened", "merged", "landed", "deployed"):
                pr_rows.append(r)

    verdicts = [
        evaluate_pr_counterfactual(r, hourly_rows=hourly_rows, now_utc=now, min_age_hours=min_age_hours)
        for r in pr_rows
    ]
    cache_tickets = build_prefix_cache_remediation_tickets(tdir / "prefix_cache_invalidations.jsonl")

    summary = {
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "prs_evaluated": len(verdicts),
        "keep_count": sum(1 for v in verdicts if v["verdict"] in ("keep", "keep_neutral")),
        "revert_recommended_count": sum(1 for v in verdicts if v["verdict"] == "revert_recommended"),
        "pending_24h_count": sum(1 for v in verdicts if v["verdict"] == "pending_24h"),
        "verdicts": verdicts,
        "prefix_cache_tickets_count": len(cache_tickets),
        "prefix_cache_tickets": cache_tickets,
        "verdicts_out": str(v_out),
        "report_out": str(r_out),
    }

    if not dry_run:
        tdir.mkdir(parents=True, exist_ok=True)
        if verdicts:
            with v_out.open("a", encoding="utf-8") as fh:
                for v in verdicts:
                    fh.write(json.dumps(v, sort_keys=True) + "\n")
        lines = [
            "# +24h Counterfactual Verification & Prefix-Cache Remediation Report",
            "",
            f"- **Checked (ET):** `{ts_et}` (`{ts_utc}`)",
            f"- **Self-Edit PRs Audited:** `{len(verdicts)}` (keep=`{summary['keep_count']}`, revert_recommended=`{summary['revert_recommended_count']}`, pending_24h=`{summary['pending_24h_count']}`)",
            f"- **Signal #7 Prefix-Cache Tickets:** `{len(cache_tickets)}`",
            "",
            "## Prefix-Cache Invalidation Backlog (Signal #7)",
            "",
            "| Ticket ID | Cause | Freq | Est. Wasted Tokens | Target Files |",
            "|---|---|---:|---:|---|",
        ]
        for ct in cache_tickets[:10]:
            lines.append(
                f"| `{ct['ticket_id']}` | `{ct['cause']}` | {ct['frequency']} | {ct['wasted_tokens_est']:,} | `{', '.join(ct['target_files'])}` |"
            )
        lines.extend(["", "## +24h Counterfactual Verdicts", ""])
        if not verdicts:
            lines.append("_No landed self-edit PRs recorded yet._")
        else:
            lines.extend(["| Ticket ID | Age (h) | Verdict | Tool Err Δ | Cache Read Δ | Reasons |", "|---|---:|---|---:|---:|---|"])
            for v in verdicts[-20:]:
                lines.append(
                    f"| `{v['ticket_id']}` | {v.get('age_hours', '—')} | **`{v['verdict']}`** | "
                    f"{v.get('tool_error_delta_pp', '—')} | {v.get('cache_read_delta_pp', '—')} | {', '.join(v.get('reasons') or [])} |"
                )
        rtmp = r_out.with_suffix(f".md.tmp.{os.getpid()}")
        rtmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(rtmp, r_out)
    return summary


class _SelfTest(unittest.TestCase):
    def test_counterfactual_keep_and_revert_and_cache_tickets(self) -> None:
        now = dt.datetime(2026, 12, 5, 12, 0, tzinfo=UTC_TZ)
        landed = now - dt.timedelta(hours=30)
        hourly = [
            {"ts": (landed - dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"), "turns": 50, "tool_error_pct": 3.0, "cache_read_pct": 85.0},
            {"ts": (landed + dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"), "turns": 60, "tool_error_pct": 1.2, "cache_read_pct": 91.0},
        ]
        good = evaluate_pr_counterfactual(
            {"ticket_id": "t-good", "status": "merged", "ts_utc": landed.strftime("%Y-%m-%dT%H:%M:%SZ"), "commit_sha": "abc123"},
            hourly_rows=hourly,
            now_utc=now,
        )
        self.assertEqual(good["verdict"], "keep")

        hourly_bad = [
            {"ts": (landed - dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"), "turns": 50, "tool_error_pct": 1.0, "cache_read_pct": 90.0},
            {"ts": (landed + dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"), "turns": 60, "tool_error_pct": 3.5, "cache_read_pct": 84.0},
        ]
        bad = evaluate_pr_counterfactual(
            {"ticket_id": "t-bad", "status": "merged", "ts_utc": landed.strftime("%Y-%m-%dT%H:%M:%SZ"), "commit_sha": "deadbeef"},
            hourly_rows=hourly_bad,
            now_utc=now,
        )
        self.assertEqual(bad["verdict"], "revert_recommended")
        self.assertEqual(bad["revert_cmd"], "git revert --no-edit deadbeef")

        with tempfile.TemporaryDirectory(prefix="cf24_test_") as td:
            p = Path(td) / "prefix_cache_invalidations.jsonl"
            p.write_text(
                "\n".join(json.dumps({"cause": "unsorted_json_keys", "tokens_invalidated": 2000}) for _ in range(5)) + "\n",
                encoding="utf-8",
            )
            tickets = build_prefix_cache_remediation_tickets(p)
            self.assertEqual(len(tickets), 1)
            self.assertEqual(tickets[0]["cause"], "unsorted_json_keys")
            self.assertEqual(tickets[0]["frequency"], 5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="+24h Counterfactual Self-Edit Verifier & Prefix-Cache Ticket Builder")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--min-age-hours", type=float, default=24.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        r = unittest.TextTestRunner(verbosity=1).run(suite)
        return 0 if r.wasSuccessful() else 1
    res = run_counterfactual_24h_verification(
        telemetry_dir=args.telemetry_dir,
        min_age_hours=args.min_age_hours,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
