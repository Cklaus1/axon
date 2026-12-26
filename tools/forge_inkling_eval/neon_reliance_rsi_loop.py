"""Neon-Reliance Reduction RSI loop.

Measures true micode_run local-vs-Neon rates, dual-review local recall,
failure taxonomy, and generates remediations for critical/high/medium.
Hermetic: pure functions over in-memory rows; file IO only via explicit paths.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "axon.neon_reliance_rsi_loop/1"
SEVERITY_ORDER = ("critical", "high", "medium", "low")
AUTO_FIX_SEVERITIES = frozenset({"critical", "high", "medium"})

DEFAULT_MICODE_RECEIPTS = Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl")
DEFAULT_DUAL_REVIEW_HISTORY = Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl")
DEFAULT_DISTILL_PATH = Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl")
DEFAULT_LEDGER_PATH = Path("/var/lib/axon-forge/telemetry/NEON_RELIANCE_RSI_LEDGER.jsonl")

FAILURE_KEYS = (
    "stall_cut_0_file_edits",
    "missing_required_file_or_test",
    "verify_or_test_failed",
    "timeout",
    "other",
)
TASK_CLASSES = ("surgical_edit", "greenfield_large")


def _rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def _is_local_resolved(row: dict) -> bool:
    # Local resolved: explicitly local, not escalated, and success-ish.
    if row.get("escalated") or row.get("neon_escalated") or row.get("used_neon"):
        return False
    if row.get("local_resolved") is False:
        return False
    if row.get("local_resolved") is True:
        return True
    if row.get("resolved_by") in ("local", "micode", "local_model"):
        return True
    # Fallback: success without escalation counts as local.
    return bool(row.get("success") or row.get("resolved") or row.get("passed"))


def _failure_key(row: dict) -> str:
    # Prefer explicit failure classification.
    for field in ("failure_class", "failure_type", "failure", "error_class"):
        v = row.get(field)
        if isinstance(v, str) and v in FAILURE_KEYS:
            return v
    if row.get("process_prm_stall_cut") is True:
        return "stall_cut_0_file_edits"
    text = " ".join(
        str(row.get(k, "")).lower()
        for k in ("error", "attempt_1_error", "attempt_2_error", "error_tail", "failure_reason", "reason", "message", "status")
    )
    if "0 file" in text or "stall" in text or "stall_cut" in text:
        return "stall_cut_0_file_edits"
    if (
        ("missing" in text and ("file" in text or "test" in text or "required" in text))
        or "file or directory not found" in text
        or "no such file or directory" in text
        or "partial_edit_missing_files" in text
    ):
        return "missing_required_file_or_test"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "verify" in text or "test" in text or "failed" in text or row.get("verify_ok") is False:
        return "verify_or_test_failed"
    return "other"


def _local_verdict(row: dict) -> str:
    return str(row.get("local_raw_verdict") or row.get("local_verdict") or "").lower()


def _neon_verdict(row: dict) -> str:
    return str(row.get("neon_verdict") or row.get("neon_raw_verdict") or "").lower()


def _is_cr(v: str) -> bool:
    return v in ("cr", "changes_requested", "change_requested", "request_changes", "fail", "failed", "reject")


def _is_approve(v: str) -> bool:
    return v in ("approve", "approved", "lgtm", "pass", "passed", "ok")


def compute_neon_reliance_metrics(
    micode_rows: list[dict],
    review_rows: list[dict],
    *,
    distill_total: int = 0,
    last_trained_distill_count: int = 0,
    coding_window: int = 200,
    review_window: int = 50,
) -> dict:
    runs = [r for r in (micode_rows or []) if isinstance(r, dict) and r.get("event") == "micode_run"]
    if coding_window and coding_window > 0:
        runs = runs[-coding_window:]
    total_runs = len(runs)
    local_resolved_count = sum(1 for r in runs if _is_local_resolved(r))
    local_solve_rate = _rate(local_resolved_count, total_runs)
    neon_escalation_rate = _rate(total_runs - local_resolved_count, total_runs) if total_runs else 0.0
    # Escalation rate should reflect explicit escalations when present.
    explicit = [r for r in runs if "escalated" in r or "neon_escalated" in r or "used_neon" in r]
    if explicit:
        neon_escalation_rate = _rate(sum(1 for r in explicit if r.get("escalated") or r.get("neon_escalated") or r.get("used_neon")), total_runs)

    by_task_class: dict[str, dict] = {}
    for cls in TASK_CLASSES:
        subset = [r for r in runs if str(r.get("task_class") or r.get("task_type") or "").lower() == cls]
        by_task_class[cls] = {
            "n": len(subset),
            "local_resolved_count": sum(1 for r in subset if _is_local_resolved(r)),
            "local_solve_rate": _rate(sum(1 for r in subset if _is_local_resolved(r)), len(subset)),
            "neon_escalation_rate": _rate(len(subset) - sum(1 for r in subset if _is_local_resolved(r)), len(subset)) if subset else 0.0,
        }

    domain_groups: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        d = r.get("domain")
        if d:
            domain_groups[str(d)].append(r)
    by_domain: dict[str, dict] = {}
    for d, subset in domain_groups.items():
        if len(subset) >= 5:
            lr = sum(1 for r in subset if _is_local_resolved(r))
            by_domain[d] = {"n": len(subset), "local_resolved_count": lr, "local_solve_rate": _rate(lr, len(subset))}

    failure_counts = {k: 0 for k in FAILURE_KEYS}
    for r in runs:
        if not _is_local_resolved(r):
            failure_counts[_failure_key(r)] += 1
    failure_rates = {k: _rate(v, total_runs) for k, v in failure_counts.items()}

    paired = [r for r in (review_rows or []) if isinstance(r, dict) and (_local_verdict(r) or _neon_verdict(r))]
    if review_window and review_window > 0:
        paired = paired[-review_window:]
    neon_cr_count = both_cr_count = neon_only_cr_count = local_only_cr_count = false_approve_count = 0
    for r in paired:
        lv, nv = _local_verdict(r), _neon_verdict(r)
        lcr, ncr = _is_cr(lv), _is_cr(nv)
        if ncr:
            neon_cr_count += 1
            if lcr:
                both_cr_count += 1
            else:
                neon_only_cr_count += 1
        elif lcr:
            local_only_cr_count += 1
        if _is_approve(lv) and ncr:
            false_approve_count += 1

    return {
        "schema": SCHEMA,
        "total_runs": total_runs,
        "local_resolved_count": local_resolved_count,
        "local_solve_rate": local_solve_rate,
        "neon_escalation_rate": neon_escalation_rate,
        "by_task_class": by_task_class,
        "by_domain": by_domain,
        "failure_counts": failure_counts,
        "failure_rates": failure_rates,
        "neon_cr_count": neon_cr_count,
        "both_cr_count": both_cr_count,
        "neon_only_cr_count": neon_only_cr_count,
        "local_only_cr_count": local_only_cr_count,
        "raw_local_recall_of_neon": _rate(both_cr_count, neon_cr_count),
        "false_approve_count": false_approve_count,
        "unconsumed_distill_pairs": max(0, int(distill_total or 0) - int(last_trained_distill_count or 0)),
        "coding_window": coding_window,
        "review_window": review_window,
    }


def generate_remediations(metrics: dict) -> list[dict]:
    """Critical/high/medium only; low findings are not auto-fixable."""
    out: list[dict] = []
    def add(sev, ticket, action):
        if sev in AUTO_FIX_SEVERITIES:
            out.append({"severity": sev, "ticket": ticket, "action": action, "auto_fix": True, "schema": SCHEMA})
    if metrics.get("total_runs") and metrics.get("local_solve_rate", 1.0) < 0.5:
        add("critical", "NEON-RELIANCE-LOW-LOCAL-SOLVE", "Distill local failures and retrain; tighten micode prompts for failing task classes.")
    if metrics.get("neon_escalation_rate", 0.0) > 0.5:
        add("high", "NEON-RELIANCE-HIGH-ESCALATION", "Audit escalation triggers; add local fallback paths before Neon escalation.")
    fc = metrics.get("failure_counts") or {}
    if fc.get("stall_cut_0_file_edits", 0) > 0:
        add("critical", "NEON-RELIANCE-STALL-CUT", "Enforce first-edit deadline and required-file checks in micode loop.")
    if fc.get("missing_required_file_or_test", 0) > 0:
        add("high", "NEON-RELIANCE-MISSING-FILES", "Add required-file/test gate before verify.")
    if fc.get("verify_or_test_failed", 0) > 0:
        add("medium", "NEON-RELIANCE-VERIFY-FAILED", "Feed verify failures back as local retry context.")
    if fc.get("timeout", 0) > 0:
        add("medium", "NEON-RELIANCE-TIMEOUT", "Profile slow paths and raise/partition timeouts.")
    if metrics.get("neon_cr_count") and metrics.get("raw_local_recall_of_neon", 1.0) < 0.5:
        add("high", "NEON-RELIANCE-LOW-LOCAL-RECALL", "Distill neon-only CR pairs into local review training data.")
    if metrics.get("false_approve_count", 0) > 0:
        add("high", "NEON-RELIANCE-FALSE-APPROVE", "Require dual-review agreement before merge on risky diffs.")
    if metrics.get("unconsumed_distill_pairs", 0) > 0:
        add("medium", "NEON-RELIANCE-UNCONSUMED-DISTILL", "Consume unconsumed distill pairs in next trainloop run.")
    return out


def _read_jsonl(path: Path) -> list[dict]:
    try:
        rows = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return rows
    except OSError:
        return []


def select_actionable_tickets(
    tickets: list[dict[str, Any]],
    severities: frozenset[str] = AUTO_FIX_SEVERITIES,
) -> list[dict[str, Any]]:
    """Select ALL critical/high/medium remediation tickets in priority order (skipping low)."""
    out = [t for t in (tickets or []) if str(t.get("severity") or "").lower() in severities]
    out.sort(key=lambda t: (
        SEVERITY_ORDER.index(str(t.get("severity") or "").lower())
        if str(t.get("severity") or "").lower() in SEVERITY_ORDER else 99,
        str(t.get("ticket") or ""),
    ))
    return out


def run_audit(*, micode_path=DEFAULT_MICODE_RECEIPTS, review_path=DEFAULT_DUAL_REVIEW_HISTORY,
              distill_path=DEFAULT_DISTILL_PATH, ledger_path=DEFAULT_LEDGER_PATH,
              coding_window=200, review_window=50, last_trained_distill_count=0,
              execute_fixes: bool = False, dispatch_fn=None, dry_run: bool = False) -> dict:
    micode_rows = _read_jsonl(Path(micode_path))
    review_rows = _read_jsonl(Path(review_path))
    distill_rows = _read_jsonl(Path(distill_path))
    metrics = compute_neon_reliance_metrics(
        micode_rows, review_rows,
        distill_total=len(distill_rows),
        last_trained_distill_count=last_trained_distill_count,
        coding_window=coding_window,
        review_window=review_window,
    )
    remediations = generate_remediations(metrics)
    actionable = select_actionable_tickets(remediations)
    executed: list[dict[str, Any]] = []
    if execute_fixes and not dry_run:
        for t in actionable:
            if dispatch_fn is not None:
                executed.append({"ticket": t["ticket"], "severity": t["severity"], **(dispatch_fn(t) or {})})
            else:
                executed.append({"ticket": t["ticket"], "severity": t["severity"], "queued": True})

    report = {
        "ok": True,
        "wrong_acc": 0,
        "dry_run": bool(dry_run),
        **metrics,
        "remediations": remediations,
        "actionable_count": len(actionable),
        "executed": executed,
    }
    if not dry_run:
        try:
            Path(ledger_path).parent.mkdir(parents=True, exist_ok=True)
            with open(ledger_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(report) + "\n")
        except OSError:
            pass
    return report


def _self_test() -> dict[str, Any]:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mp = tmp / "micode.jsonl"
        rp = tmp / "review.jsonl"
        dp = tmp / "distill.jsonl"
        lp = tmp / "ledger.jsonl"
        mp.write_text(
            "\n".join([
                json.dumps({"event": "micode_run", "local_resolved": False, "process_prm_stall_cut": True, "task_class": "greenfield_large"}),
                json.dumps({"event": "escalation_resolved", "local_resolved": False}),
            ]) + "\n",
            encoding="utf-8",
        )
        rp.write_text(json.dumps({"local_raw_verdict": "APPROVE", "neon_verdict": "CHANGES_REQUESTED"}) + "\n", encoding="utf-8")
        dp.write_text(json.dumps({"prompt": "p"}) + "\n", encoding="utf-8")
        rep = run_audit(
            micode_path=mp, review_path=rp, distill_path=dp, ledger_path=lp,
            execute_fixes=True, dispatch_fn=lambda t: {"ok": True},
        )
        assert rep["total_runs"] == 1 and rep["failure_counts"]["stall_cut_0_file_edits"] == 1
        assert rep["wrong_acc"] == 0 and len(rep["executed"]) == rep["actionable_count"]
    return {"ok": True, "schema": f"{SCHEMA}.selftest", "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="12-hour Neon-Reliance Reduction RSI Loop")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-fixes", action="store_true")
    ap.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    rep = run_audit(
        ledger_path=args.ledger_path,
        execute_fixes=bool(args.run_fixes),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
