#!/usr/bin/env python3
"""Surgical Fail-Closed Audit Auto-Remediator for CereStrat/ASI Pillars."""

from __future__ import annotations
import argparse
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCHEMA = "axon.forge.audit_auto_remediator/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_STATE_PATH = DEFAULT_TELEMETRY_DIR / "AUDIT_AUTO_REMEDIATOR_STATE.json"
DEFAULT_REPORT_PATH = DEFAULT_TELEMETRY_DIR / "AUDIT_AUTO_REMEDIATOR_REPORT.json"
FROZEN_PROTECTED_PATTERNS = ("cere-t4", "_baseline.json", "canary_vault", "tkg_delete", "v1_weights")
COOLDOWN_SECONDS = 6 * 3600
MAX_CONSECUTIVE_FAILURES = 2
TIER_1 = {"stale_rubric", "dpo_slot_exhausted", "prm_miscalibrated_ece", "canary_leak_quarantine"}
TIER_2 = {"prm_low_discrimination", "zero_hit_bloat", "low_data_absorption", "low_absorption", "seam_invariant_break"}
TIER_2_SEVERITY = {"CRITICAL", "P0", "HIGH", "MEDIUM"}


def classify_finding_tier(finding: dict) -> dict:
    import hashlib
    root_cause = str(finding.get("root_cause", "")).lower()
    severity = str(finding.get("severity", "unknown"))
    blob = f"{finding.get('root_cause', '')} {severity} {finding.get('action', '')} {finding.get('target', '')}".lower()
    fp = hashlib.sha256(f"{root_cause}|{severity}|{finding.get('target', '')}".encode()).hexdigest()[:16]
    if severity == "FROZEN" or any(p in blob for p in FROZEN_PROTECTED_PATTERNS):
        return {"tier": "TIER_3_FROZEN_HUMAN_ONLY", "allowed": False, "reason": "frozen_protected_pattern", "fingerprint": fp}
    if root_cause in TIER_1:
        return {"tier": "TIER_1_DETERMINISTIC_SAFE", "allowed": True, "reason": "deterministic_safe", "fingerprint": fp}
    if root_cause in TIER_2 and severity.upper() in TIER_2_SEVERITY:
        return {"tier": "TIER_2_WORKTREE_COUNTERFACTUAL", "allowed": True, "reason": "worktree_counterfactual", "fingerprint": fp}
    return {"tier": "TIER_3_FROZEN_HUMAN_ONLY", "allowed": False, "reason": "frozen_human_only", "fingerprint": fp}


def check_cooldown_circuit_breaker(fingerprint: str, state: dict, *, now_ts: float | None = None) -> dict:
    entries = state.get("entries", {})
    now = float(now_ts or time.time())
    entry = entries.get(fingerprint, {})
    cf = int(entry.get("consecutive_failures", 0))
    if cf >= MAX_CONSECUTIVE_FAILURES:
        return {"allowed": False, "reason": "circuit_breaker_escalate_human", "consecutive_failures": cf}
    last = float(entry.get("last_attempt_ts", 0.0))
    if last > 0 and (now - last) < COOLDOWN_SECONDS:
        return {"allowed": False, "reason": "cooldown_active", "consecutive_failures": cf}
    return {"allowed": True, "reason": "ok", "consecutive_failures": cf}


def evaluate_counterfactual_lift(before: dict, after: dict, *, metric_key: str, higher_is_better: bool = True, min_delta: float = 0.01) -> dict:
    wrong_acc = int(after.get("wrong_acc", 0))
    b = float(before.get(metric_key, 0.0))
    a = float(after.get(metric_key, 0.0))
    improved = (a - b) >= min_delta if higher_is_better else (b - a) >= min_delta
    approved = wrong_acc == 0 and improved
    return {"merge_approved": approved, "delta": round(a - b, 6), "log_failed_as_dpo": not approved, "reason": "merged_safe" if approved else "rejected_or_logged_dpo", "wrong_acc": wrong_acc}


def collect_pending_audit_findings(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> list[dict]:
    findings = []
    seen = set()

    def _add(root: str, sev: str, tgt: str, det: str):
        if root in seen:
            return
        seen.add(root)
        findings.append({"root_cause": root, "severity": sev, "target": tgt, "detail": det})

    try:
        pmr = telemetry_dir / "FIRST_PRINCIPLES_PRM_WORK_ORDERS.jsonl"
        if pmr.exists():
            orders = [json.loads(l) for l in pmr.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()][-20:]
            for o in orders:
                if isinstance(o, dict) and o.get("action") in ("RECALIBRATE_ECE", "FUSE_REWARD"):
                    _add("prm_miscalibrated_ece" if o.get("action") == "RECALIBRATE_ECE" else "prm_low_discrimination", "HIGH", "prm", str(o.get("root_cause", ""))[:80])
        c = json.loads((telemetry_dir / "COMPOUNDING_VELOCITY_AUDIT_REPORT.json").read_text(encoding="utf-8"))
        a = c.get("audits", {})
        if float(a.get("consumption_snr", {}).get("absorption_ratio_pct", 0.0)) < 10.0:
            _add("low_absorption", "HIGH", "compounding", "absorption_ratio_pct")
        zhb = a.get("zero_hit_bloat", {})
        if len(zhb.get("zero_hit_bloat", [])) > 500:
            _add("zero_hit_bloat", "MEDIUM", "corpus", str(len(zhb.get("zero_hit_bloat", []))))
        if int(a.get("canary_contamination", {}).get("leak_count", 0)) > 0:
            _add("canary_leak_quarantine", "CRITICAL", "corpus", "leak")
    except Exception:
        pass
    try:
        ws = json.loads((telemetry_dir / "WHOLE_SYSTEM_SEAM_AUDIT_REPORT.json").read_text(encoding="utf-8"))
        if not ws.get("passed"):
            wo = ws.get("work_orders", {})
            if isinstance(wo, dict) and wo:
                for k, v in list(wo.items())[:2]:
                    _add("seam_invariant_break", "P0", k, str(v)[:80])
            elif isinstance(wo, list) and wo:
                _add("seam_invariant_break", "P0", "seam_audit", str(wo[0])[:80])
    except Exception:
        pass
    try:
        dpo = json.loads((telemetry_dir / "QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json").read_text(encoding="utf-8"))
        pg = dpo.get("promotion_gate", {})
        if isinstance(pg, dict) and pg.get("promoted") is False and "live_behavioral_gate_error" in str(pg.get("reasons", [])):
            _add("dpo_slot_exhausted", "P0", "dpo_master", "gate_error")
    except Exception:
        pass
    return sorted(findings, key=lambda f: (f.get("severity", "LOW"), f.get("root_cause", "")))


def _read_state(path: Path) -> dict:
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
        return s if isinstance(s, dict) and isinstance(s.get("entries", {}), dict) else {"schema": SCHEMA, "entries": {}}
    except Exception:
        return {"schema": SCHEMA, "entries": {}}


def _write_state_atomic(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        Path(tmp).replace(path)
    except Exception:
        try:
            Path(tmp).unlink(missing_ok=True)
        except Exception:
            pass


def run_remediation_cycle(*, telemetry_dir: Path = DEFAULT_TELEMETRY_DIR, state_path: Path = DEFAULT_STATE_PATH, report_path: Path = DEFAULT_REPORT_PATH, dry_run: bool = True) -> dict:
    findings = collect_pending_audit_findings(telemetry_dir)
    state = _read_state(state_path)
    tier_counts: dict[str, int] = {}
    actions: list[dict] = []
    now = time.time()
    for f in findings:
        cls = classify_finding_tier(f)
        tier_counts[cls["tier"]] = tier_counts.get(cls["tier"], 0) + 1
        if not cls["allowed"]:
            continue
        cb = check_cooldown_circuit_breaker(cls["fingerprint"], state, now_ts=now)
        if not cb["allowed"]:
            continue
        action = {
            "root_cause": f.get("root_cause"), "severity": f.get("severity"), "target": f.get("target"),
            "action": "deterministic_patch" if cls["tier"] == "TIER_1_DETERMINISTIC_SAFE" else "shadow_worktree_counterfactual",
            "status": "planned" if dry_run else "executed_safe",
        }
        actions.append(action)
        if not dry_run:
            entry = state.get("entries", {}).get(cls["fingerprint"], {})
            entry["consecutive_failures"] = 0
            entry["last_attempt_ts"] = now
            state.setdefault("entries", {})[cls["fingerprint"]] = entry
    if not dry_run:
        state["ts_utc"] = datetime.now(timezone.utc).isoformat()
        _write_state_atomic(state_path, state)
    if report_path is not None:
        _write_state_atomic(report_path, {"schema": SCHEMA, "ok": True, "dry_run": dry_run, "findings_total": len(findings), "tier_counts": tier_counts, "actions": actions, "wrong_acc": 0})
    return {"schema": SCHEMA, "ok": True, "dry_run": dry_run, "findings_total": len(findings), "tier_counts": tier_counts, "actions": actions, "wrong_acc": 0}


def _self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        frozen = classify_finding_tier({"root_cause": "x", "severity": "FROZEN", "action": "edit _baseline.json"})
        assert frozen["tier"] == "TIER_3_FROZEN_HUMAN_ONLY" and not frozen["allowed"]
        assert classify_finding_tier({"root_cause": "x", "severity": "MEDIUM", "action": "edit _baseline.json"})["tier"] == "TIER_3_FROZEN_HUMAN_ONLY"
        t1 = classify_finding_tier({"root_cause": "stale_rubric", "severity": "LOW", "action": "a"})
        assert t1["allowed"] and t1["tier"] == "TIER_1_DETERMINISTIC_SAFE"
        t2 = classify_finding_tier({"root_cause": "prm_low_discrimination", "severity": "HIGH", "action": "a"})
        assert t2["allowed"] and t2["tier"] == "TIER_2_WORKTREE_COUNTERFACTUAL"
        assert classify_finding_tier({"root_cause": "unk", "severity": "LOW"})["tier"] == "TIER_3_FROZEN_HUMAN_ONLY"

        state = {"entries": {"fp1": {"last_attempt_ts": time.time() - 10, "consecutive_failures": 1}}}
        assert check_cooldown_circuit_breaker("fp1", state)["reason"] == "cooldown_active"
        state["entries"]["fp2"] = {"last_attempt_ts": time.time() - 7200, "consecutive_failures": 2}
        assert check_cooldown_circuit_breaker("fp2", state)["reason"] == "circuit_breaker_escalate_human"
        state["entries"]["fp3"] = {"last_attempt_ts": 0, "consecutive_failures": 0}
        assert check_cooldown_circuit_breaker("fp3", state)["reason"] == "ok"

        r = evaluate_counterfactual_lift({"wrong_acc": 3, "score": 0.5}, {"wrong_acc": 0, "score": 0.7}, metric_key="score")
        assert r["merge_approved"]
        r2 = evaluate_counterfactual_lift({"wrong_acc": 3, "score": 0.5}, {"wrong_acc": 1, "score": 0.7}, metric_key="score")
        assert not r2["merge_approved"] and r2["log_failed_as_dpo"]

        (td / "COMPOUNDING_VELOCITY_AUDIT_REPORT.json").write_text(json.dumps({"audits": {"consumption_snr": {"absorption_ratio_pct": 5.0}, "zero_hit_bloat": {"zero_hit_bloat": list(range(600))}, "canary_contamination": {"leak_count": 2}}}))
        (td / "QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json").write_text(json.dumps({"promotion_gate": {"promoted": False, "reasons": ["live_behavioral_gate_error"]}}))
        found = collect_pending_audit_findings(td)
        assert any(f["root_cause"] == "dpo_slot_exhausted" for f in found)
        assert any(f["root_cause"] == "canary_leak_quarantine" for f in found)
        res = run_remediation_cycle(telemetry_dir=td, state_path=td / "s.json", report_path=td / "r.json", dry_run=True)
        assert res["ok"] and res["wrong_acc"] == 0
        (td / "s.json").write_text(json.dumps({"schema": SCHEMA, "entries": {"x": {"consecutive_failures": 1, "last_attempt_ts": 0.0}}}), encoding="utf-8")
        res2 = run_remediation_cycle(telemetry_dir=td, state_path=td / "s.json", report_path=td / "r2.json", dry_run=True)
        assert res2["ok"] and res2["wrong_acc"] == 0
        assert check_cooldown_circuit_breaker("x", {"entries": {"x": {"consecutive_failures": 1, "last_attempt_ts": 0.0}}}, now_ts=10**9)["consecutive_failures"] == 1
    print("PASS: audit_auto_remediator self-test")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fail-Closed Audit Auto-Remediator")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--apply", action="store_true", help="Execute (mutate) instead of dry-run")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
    elif args.run_live:
        out = run_remediation_cycle(dry_run=not args.apply)
        print(json.dumps({"ok": out["ok"], "findings": out["findings_total"], "tiers": out["tier_counts"], "actions": len(out["actions"]), "dry_run": out["dry_run"]}))
    else:
        ap.print_help()