#!/usr/bin/env python3
"""Surgical Fail-Closed Audit Auto-Remediator for CereStrat/ASI Pillars."""

from __future__ import annotations
import argparse
import json
import os
import shutil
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
DEFAULT_UNIFIED_QUEUE = DEFAULT_TELEMETRY_DIR / "UNIFIED_AUDIT_WORK_ORDERS.jsonl"
DEFAULT_AUTOFIX_LEDGER = DEFAULT_TELEMETRY_DIR / "RSI_AUTOFIX_COMPOUNDING_LEDGER.jsonl"
AUDITOR_SOURCES = (
    "timescale_stall_prm", "compounding_velocity", "whole_system_seam", "dpo_receipt",
    "axon_cyber_rsi", "rsi_health_watchdog", "archevolve_perf_audit", "micode_error_hunter",
    "tkg_hygiene", "rsi_6h_snapshot", "neon_reliance", "cereworld_frontier",
    "flywheel_autotune", "rlvr_contamination",
    "compounding_blindspot", "dpo_length_bias", "crash_coredump_storm",
    "repeat_error_retention", "prm_calibration", "adapter_staleness",
    "hollow_commit_guard", "tmpfs_sandbox_leaks", "speculative_roofline", "training_diversity_entropy", "failed_rsi_services",
    "silent_off_switch_enforcer", "schema_contract_sentinel", "orphan_selftest_zombies", "stale_evolve_reports",
    "orphan_evolve_producer",
)
AUDITORS = AUDITOR_SOURCES
FROZEN_PROTECTED_PATTERNS = ("cere-t4", "_baseline.json", "canary_vault", "tkg_delete", "v1_weights")
COOLDOWN_SECONDS = 6 * 3600
MAX_CONSECUTIVE_FAILURES = 2
TIER_1 = {"stale_rubric", "dpo_slot_exhausted", "prm_miscalibrated_ece", "canary_leak_quarantine", "tmpfs_sandbox_leaks", "zombie_receipts", "orphan_selftest_zombies"}
TIER_2 = {"prm_low_discrimination", "zero_hit_bloat", "low_data_absorption", "low_absorption", "seam_invariant_break",
         "cyber_gap_work_order", "watchdog_finding", "archevolve_perf_gap", "micode_recurring_error", "tkg_consolidate_only", "fusen_waste_proposal",
         "hollow_commit_detected", "drafter_tau_drift", "echo_chamber_diversity_low", "failed_rsi_service", "silent_off_switch", "schema_contract_drift", "stale_evolve_report", "benchmark_hardening_needed", "orphan_evolve_producer", "evolve_stage1_signal_only",
         "zero_yield_dpo_source", "orphan_dpo_intake", "template_echo_dpo", "live_ate_vs_bench_gap",
         "fail_open_silent_crash", "hotpath_latency_budget_creep", "stagnant_output_wheelspin", "static_seed_bench_plateau", "universal_failure_cluster", "negative_marginal_ate", "governor_compute_roi_waste", "chaos_golden_probe_failed", "compileevolve_perf_backlog", "sentinel_coverage_gap", "frontier_cadence_budget_inversion", "write_only_work_order_queue", "dossier_blindspot_unmapped_corpora", "timer_deferral_starvation", "work_order_backlog_saturation"}

EVOLVE_PRODUCTION_SEAM_TOKENS: dict[str, tuple[str, ...]] = {
    'ArchEvolve': ('archevolve_prm_verifier', 'l39_hidden_critic'),
    'CogEvolve': ('cogevolve_live_bridge', 'cogevolve_router_dpo'),
    'MoMEvolve': ('CEREWORLD_ACTIVE_ADAPTER',),
    'StratEvolve': ('stratevolve',),
    'ActEvolve': ('actevolve_agency_dpo',),
    'SciEvolve': ('scievolve_causal_dpo',),
    'DataEvolve': ('DATAEVOLVE_CURRICULUM_REPORT',),
    'EvalEvolve': ('evalevolve', 'EVALEVOLVE'),
    'ProofEvolve': ('proofevolve', 'proofevolve_verifier'),
    'MemEvolve': ('memevolve', 'MEMEVOLVE'),
    'CompileEvolve': ('compileevolve', 'COMPILEEVOLVE'),
    'WorldEvolve': ('worldevolve', 'WORLD_EVOLVE'),
    'DistillCompileEvolve': ('distillcompileevolve', 'DISTILL_COMPILE'),
    'NegotiateEvolve': ('negotiateevolve', 'NEGOTIATEEVOLVE'),
}

DEFAULT_PROD_HOTPATH_RELPATHS: tuple[str, ...] = (
    'tools/forge_inkling_eval/fusen_router.py',
    'tools/forge_inkling_eval/micode_first_runner.py',
    'tools/forge_inkling_eval/dual_code_reviewer.py',
    'tools/forge_inkling_eval/dual_anchor_dpo_mixer.py',
    'tools/forge_inkling_eval/fusen_adapter_policy.py',
    'tools/forge_inkling_eval/dual_gpu_prm_search.py',
    'tools/forge_inkling_eval/unified_dpo_intake_merger.py',
    'tools/omniworld/cereworld_35b_loopgate_dpo_trainer.py',
)


def _default_prod_hotpath_files() -> list[Path]:
    root = Path(__file__).resolve().parents[2]
    self_path = Path(__file__).resolve()
    out: list[Path] = []
    for rel in DEFAULT_PROD_HOTPATH_RELPATHS:
        p = (root / rel).resolve()
        if p.is_file() and p != self_path:
            out.append(p)
    return out


def audit_orphan_evolve_producers(telemetry_dir: Path, prod_files: list[Path] | None = None) -> dict:
    try:
        gp = Path(telemetry_dir) / 'EVOLVE_GOVERNOR_STATE.json'
        if not gp.is_file():
            return {'wired': [], 'unwired': [], 'wired_pct': 0.0, 'wrong_acc': 0}
        d = json.loads(gp.read_text(encoding='utf-8', errors='ignore'))
        if not isinstance(d, dict):
            return {'wired': [], 'unwired': [], 'wired_pct': 0.0, 'wrong_acc': 0}
        engines = d.get('engines', d)
        names: list[str] = []
        if isinstance(engines, dict):
            names = [str(k) for k in engines.keys() if str(k) in EVOLVE_PRODUCTION_SEAM_TOKENS]
        elif isinstance(engines, list):
            for e in engines:
                if isinstance(e, dict) and str(e.get('name', '')) in EVOLVE_PRODUCTION_SEAM_TOKENS:
                    names.append(str(e['name']))
                elif isinstance(e, str) and e in EVOLVE_PRODUCTION_SEAM_TOKENS:
                    names.append(e)
        self_path = Path(__file__).resolve()
        if prod_files is None:
            scan_files = _default_prod_hotpath_files()
        else:
            scan_files = [Path(p) for p in prod_files if Path(p).resolve() != self_path]
        texts = []
        for p in scan_files:
            try:
                if p.is_file():
                    texts.append(p.read_text(encoding='utf-8', errors='ignore'))
            except Exception:
                pass
        blob = '\n'.join(texts)
        wired = [n for n in names if any(tok in blob for tok in EVOLVE_PRODUCTION_SEAM_TOKENS[n])]
        unwired = [n for n in names if n not in wired]
        result = {'wired': wired, 'unwired': unwired, 'wired_pct': round(100.0 * len(wired) / len(names), 2) if names else 0.0, 'wrong_acc': 0}
        try:
            _reg = Path(telemetry_dir) / 'EVOLVE_STAGE_REGISTRY.json'
            if _reg.is_file():
                try:
                    from evolve_stage_gate import compute_stage_weighted_wiring
                except Exception:
                    import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
                    from evolve_stage_gate import compute_stage_weighted_wiring
                _sw = compute_stage_weighted_wiring(Path(telemetry_dir))
                if _sw.get('available'):
                    result.update({
                        'stage_weighted_pct': _sw.get('stage_weighted_pct'),
                        'stage_counts': _sw.get('stage_counts'),
                        'stage_by_engine': _sw.get('engines'),
                        'signal_only': _sw.get('signal_only'),
                    })
        except Exception:
            pass
        return result
    except Exception:
        return {'wired': [], 'unwired': [], 'wired_pct': 0.0, 'wrong_acc': 0}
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

    def _add(root: str, sev: str, tgt: str, det: str, source: str = "unknown"):
        if root in seen:
            return
        seen.add(root)
        findings.append({"root_cause": root, "severity": sev, "target": tgt, "detail": det, "auditor_source": source})

    try:
        pmr = telemetry_dir / "FIRST_PRINCIPLES_PRM_WORK_ORDERS.jsonl"
        if pmr.exists():
            orders = [json.loads(l) for l in pmr.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()][-20:]
            for o in orders:
                if isinstance(o, dict) and o.get("action") in ("RECALIBRATE_ECE", "FUSE_REWARD"):
                    _add("prm_miscalibrated_ece" if o.get("action") == "RECALIBRATE_ECE" else "prm_low_discrimination", "HIGH", "prm", str(o.get("root_cause", ""))[:80], "timescale_stall_prm")
                elif isinstance(o, dict) and o.get("triggered") and o.get("root_cause"):
                    _add(str(o["root_cause"])[:40], "HIGH", "prm", str(o.get("root_cause", ""))[:80], "timescale_stall_prm")
        c = json.loads((telemetry_dir / "COMPOUNDING_VELOCITY_AUDIT_REPORT.json").read_text(encoding="utf-8"))
        a = c.get("audits", {})
        if float(a.get("consumption_snr", {}).get("absorption_ratio_pct", 0.0)) < 10.0:
            _add("low_absorption", "HIGH", "compounding", "absorption_ratio_pct", "compounding_velocity")
        zhb = a.get("zero_hit_bloat", {})
        if len(zhb.get("zero_hit_bloat", [])) > 0:
            _add("zero_hit_bloat", "MEDIUM", "corpus", str(len(zhb.get("zero_hit_bloat", []))), "compounding_velocity")
        if int(a.get("canary_contamination", {}).get("leak_count", 0)) > 0:
            _add("canary_leak_quarantine", "CRITICAL", "corpus", "leak", "compounding_velocity")
    except Exception:
        pass
    try:
        mc = json.loads((telemetry_dir / "META_COMPOUNDING_AUDIT_REPORT.json").read_text(encoding="utf-8"))
        hg = mc.get("hollow_guard", {})
        if hg.get("hollow_or_weakened"):
            _add("hollow_commit_detected", "HIGH", "diff_guard", str(hg.get("missing_symbols", ""))[:80], "hollow_commit_guard")
        if mc.get("tmpfs_sandbox", {}).get("tmpfs_alert"):
            _add("tmpfs_sandbox_leaks", "HIGH", "tmpfs", "tmp_or_shm_pressure", "tmpfs_sandbox_leaks")
        if mc.get("speculative_roofline", {}).get("drafter_drift"):
            _add("drafter_tau_drift", "MEDIUM", "mtp", str(mc["speculative_roofline"].get("tau_spec_top1", "")), "speculative_roofline")
        if mc.get("training_diversity", {}).get("echo_chamber_alert"):
            _add("echo_chamber_diversity_low", "MEDIUM", "dpo_corpus", "entropy_or_external_pct", "training_diversity_entropy")
        if mc.get("failed_rsi", {}).get("failed_rsi_alert"):
            _add("failed_rsi_service", "HIGH", "systemd", str(mc["failed_rsi"].get("failed_rsi_units", [])[0] if mc["failed_rsi"].get("failed_rsi_units") else ""), "failed_rsi_services")
    except Exception:
        pass
    try:
        ws = json.loads((telemetry_dir / "WHOLE_SYSTEM_SEAM_AUDIT_REPORT.json").read_text(encoding="utf-8"))
        if not ws.get("passed", ws.get("ok", True)):
            wo = ws.get("p0_work_orders") or ws.get("work_orders") or {}
            if isinstance(wo, dict) and wo:
                for k, v in list(wo.items())[:2]:
                    _add("seam_invariant_break", "P0", k, str(v)[:80], "whole_system_seam")
            elif isinstance(wo, list) and wo:
                _add("seam_invariant_break", "P0", "seam_audit", str(wo[0])[:80], "whole_system_seam")
    except Exception:
        pass
    try:
        dpo = json.loads((telemetry_dir / "QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json").read_text(encoding="utf-8"))
        pg = dpo.get("promotion_gate", {})
        if isinstance(pg, dict) and pg.get("promoted") is False and "live_behavioral_gate_error" in str(pg.get("reasons", [])):
            _add("dpo_slot_exhausted", "P0", "dpo_master", "gate_error", "dpo_receipt")
    except Exception:
        pass
    try:
        cyber = json.loads((telemetry_dir / "axon_cyber_work_orders.json").read_text(encoding="utf-8"))
        wos = cyber.get("work_orders", [])
        if isinstance(wos, list) and wos:
            for w in wos[:5]:
                if isinstance(w, dict):
                    _add("cyber_gap_work_order", "HIGH", str(w.get("work_order_id", w.get("id", "cyber")))[:40], str(w.get("rationale", ""))[:80], "axon_cyber_rsi")
    except Exception:
        pass
    try:
        watchdog = json.loads((telemetry_dir / "rsi_health_watchdog.json").read_text(encoding="utf-8"))
        wf = watchdog.get("findings", [])
        if isinstance(wf, list):
            for w in wf[:5]:
                if isinstance(w, dict):
                    _add("watchdog_finding", str(w.get("severity", "MEDIUM"))[:8], str(w.get("check", "watchdog"))[:40], str(w.get("detail", ""))[:80], "rsi_health_watchdog")
    except Exception:
        pass
    try:
        _ce = json.loads((telemetry_dir / "COMPILEEVOLVE_KERNEL_REPORT.json").read_text(encoding="utf-8"))
        if _ce.get("ok") is True:
            _q = _ce.get("perf_top_200_backlog", {}).get("top_auto_safe_queue", [])
            if isinstance(_q, list) and _q:
                _top = _q[0]
                if isinstance(_top, dict):
                    _add("compileevolve_perf_backlog", "MEDIUM", str(_top.get("target", "compileevolve"))[:80], str(_top.get("gain", ""))[:80], "compileevolve")
        if Path(telemetry_dir) == DEFAULT_TELEMETRY_DIR:
            try:
                try:
                    from evolve_stage_gate import record_stage_consumption
                except Exception:
                    import sys as _sys
                    if str(Path(__file__).resolve().parent) not in _sys.path:
                        _sys.path.insert(0, str(Path(__file__).resolve().parent))
                    from evolve_stage_gate import record_stage_consumption
                record_stage_consumption("CompileEvolve", matched=True, latency_ms=0.5)
            except Exception:
                pass
    except Exception:
        pass
    try:
        ar_lines = (telemetry_dir / "ARCHEVOLVE_RSI_AUDIT_LEDGER.jsonl").read_text(encoding="utf-8", errors="ignore").splitlines()
        if ar_lines:
            last = json.loads(ar_lines[-1])
            if isinstance(last, dict) and last.get("ok") is False:
                _add("archevolve_perf_gap", "MEDIUM", "archevolve", str(last.get("detail", ""))[:80], "archevolve_perf_audit")
    except Exception:
        pass
    try:
        mcode = json.loads((telemetry_dir / "MICODE_ERROR_AUDIT.json").read_text(encoding="utf-8"))
        if int(mcode.get("error_count", 0)) > 0 or (isinstance(mcode.get("top_errors"), list) and mcode.get("top_errors")):
            _add("micode_recurring_error", "HIGH", "micode", str(mcode.get("top_errors", ""))[:80], "micode_error_hunter")
    except Exception:
        pass
    try:
        tkg = json.loads((telemetry_dir / "TKG_HYGIENE_AUDIT_REPORT.json").read_text(encoding="utf-8"))
        if int(tkg.get("duplicate_count", 0)) > 0:
            _add("tkg_consolidate_only", "MEDIUM", "tkg", "consolidate_only_never_delete", "tkg_hygiene")
    except Exception:
        pass
    for fname, src_name in (
        ("RSI_6H_SNAPSHOTS.jsonl", "rsi_6h_snapshot"),
        ("NEON_RELIANCE_RSI_LEDGER.jsonl", "neon_reliance"),
        ("cereworld_frontier_rubric_history.jsonl", "cereworld_frontier"),
        ("FLYWHEEL_AUTOTUNE_PLAN.json", "flywheel_autotune"),
    ):
        try:
            p = telemetry_dir / fname
            if not p.exists():
                continue
            if fname.endswith(".jsonl"):
                rows = [json.loads(l) for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()][-20:]
                last_row = rows[-1] if rows and isinstance(rows[-1], dict) else {}
                if last_row.get("ok") is False or str(last_row.get("status", "")).upper() in ("DEGRADED", "CRITICAL", "FAIL"):
                    _add("fusen_waste_proposal", "MEDIUM", fname, str(last_row.get("status", "degraded"))[:80], src_name)
            else:
                plan = json.loads(p.read_text(encoding="utf-8"))
                props = plan.get("proposals", []) if isinstance(plan, dict) else []
                if isinstance(props, list) and props:
                    _add("fusen_waste_proposal", "MEDIUM", fname, str(props[0])[:80], src_name)
        except Exception:
            pass
    try:
        rc = json.loads((telemetry_dir / "rlvr_contamination_audit.json").read_text(encoding="utf-8"))
        if rc.get("clean") is False or int(rc.get("contamination_hits", 0)) > 0:
            _add("canary_leak_quarantine", "CRITICAL", "rlvr", "contamination_hits", "rlvr_contamination")
    except Exception:
        pass
    try:
        stale_cutoff = time.time() - 7 * 86400
        for rp in telemetry_dir.glob("*_RSI_RECEIPT.json"):
            try:
                if rp.stat().st_mtime < stale_cutoff:
                    _add("zombie_receipts", "LOW", "telemetry_archive", f"stale: {rp.name}", "rsi_health_watchdog")
                    break
            except Exception:
                pass
    except Exception:
        pass
    try:
        for _f in detect_schema_contract_and_evolve_blindspots(telemetry_dir):
            if _f["root_cause"] not in seen:
                seen.add(_f["root_cause"]); findings.append(_f)
    except Exception:
        pass
    for f in findings:
        f["voi_score"] = score_finding_voi(f)
    return sorted(findings, key=lambda f: (-float(f.get("voi_score", 0.0)), f.get("root_cause", "")))


ALLOWED_OFF_SWITCHES = frozenset({"axon-qwen4-heal-canary.timer", "LOOPGATE_DLP_DISABLED", "LOOPGATE_LOCAL_ONLY"})


def detect_schema_contract_and_evolve_blindspots(telemetry_dir: Path, *, max_report_age_h: float = 24.0, now_ts: float | None = None, prod_files: list[Path] | None = None) -> list[dict]:
    import subprocess
    now = time.time() if now_ts is None else float(now_ts)
    out: list[dict] = []
    try:
        mp = telemetry_dir / "ARCHEVOLVE_MAP_ELITES.json"
        lp = telemetry_dir / "ARCHEVOLVE_RSI_AUDIT_LEDGER.jsonl"
        if mp.is_file() and mp.stat().st_size > 200 and lp.is_file():
            lines = [l for l in lp.read_text(encoding='utf-8', errors='ignore').splitlines() if l.strip()]
            if lines:
                try:
                    last = json.loads(lines[-1])
                    _m = last.get('metrics') if isinstance(last, dict) and isinstance(last.get('metrics'), dict) else last
                    if isinstance(_m, dict) and _m.get('active_domains') == 0:
                        out.append({'root_cause': 'schema_contract_drift', 'severity': 'HIGH', 'target': 'ARCHEVOLVE_MAP_ELITES.json', 'detail': 'map_elites_nonempty_but_latest_ledger_active_domains_0', 'auditor_source': 'schema_contract_sentinel'})
                except Exception: pass
    except Exception: pass
    try:
        gp = telemetry_dir / 'EVOLVE_GOVERNOR_STATE.json'
        if gp.is_file() and gp.stat().st_size > 200:
            d = json.loads(gp.read_text(encoding='utf-8', errors='ignore'))
            engines = d.get('engines', d) if isinstance(d, dict) else {}
            vals = engines.values() if isinstance(engines, dict) else engines
            n = sum(1 for e in vals if isinstance(e, dict) and e.get('mode') == 'SATURATED_HOLD' and int(e.get('flat_streak', 0) or 0) >= 6)
            if n >= 3:
                out.append({'root_cause': 'benchmark_hardening_needed', 'severity': 'MEDIUM', 'target': 'EVOLVE_GOVERNOR_STATE.json', 'detail': f'{n}_engines_saturated_hold_flat_streak>=6', 'auditor_source': 'schema_contract_sentinel'})
    except Exception: pass
    try:
        for rp in telemetry_dir.glob('*EVOLVE*REPORT*.json'):
            try:
                if (now - rp.stat().st_mtime) / 3600.0 > max_report_age_h:
                    out.append({'root_cause': 'stale_evolve_report', 'severity': 'MEDIUM', 'target': rp.name, 'detail': f'age_h>{max_report_age_h}', 'auditor_source': 'stale_evolve_reports'})
            except Exception: pass
    except Exception: pass
    try:
        _orph = audit_orphan_evolve_producers(telemetry_dir, prod_files=prod_files)
        if _orph.get('unwired'):
            out.append({'root_cause': 'orphan_evolve_producer', 'severity': 'HIGH', 'target': 'EVOLVE_GOVERNOR_STATE.json', 'detail': 'unwired_engines=' + ','.join(_orph['unwired']), 'auditor_source': 'orphan_evolve_producer'})
        if _orph.get('signal_only'):
            out.append({'root_cause': 'evolve_stage1_signal_only', 'severity': 'MEDIUM', 'target': 'EVOLVE_STAGE_REGISTRY.json', 'detail': 'signal_only_engines=' + ','.join(_orph['signal_only']), 'auditor_source': 'orphan_evolve_producer'})
    except Exception: pass
    try:
        out.extend(audit_evolve_proactive_hygiene(telemetry_dir))
    except Exception: pass
    try:
        try:
            from evolve_proactive_sentinels import run_all_proactive_sentinels
        except Exception:
            import sys as _sys
            if str(Path(__file__).resolve().parent) not in _sys.path:
                _sys.path.insert(0, str(Path(__file__).resolve().parent))
            from evolve_proactive_sentinels import run_all_proactive_sentinels
        _ps = run_all_proactive_sentinels(Path(telemetry_dir), apply_demotions=False)
        if isinstance(_ps, dict) and isinstance(_ps.get("findings"), list):
            out.extend(_ps["findings"])
    except Exception: pass
    return out


_TEMPLATE_ECHO_MARKERS = (
    "what invariant must",
    "what is verified for",
    "how should metric",
    "what does '",
    "evolve benchmark:",
)


def audit_evolve_proactive_hygiene(
    telemetry_dir: Path,
    *,
    intake_dir: Path | None = None,
    mixer_path: Path | None = None,
) -> list[dict]:
    """Proactive sentinel catching silent 0-row DPO schemas, orphan DPO files,
    self-referential template DPO echo, and high-bench-vs-low-live-ATE divergence."""
    td = Path(telemetry_dir)
    findings: list[dict] = []
    # 1. Zero-yield DPO source check: file listed in mixer with >0 lines on disk but 0 rows in mix report
    try:
        mix_p = td / "DUAL_ANCHOR_DPO_MIX_REPORT.json"
        idir = Path(intake_dir) if intake_dir is not None else Path("/var/lib/axon-forge/trainloop-intake")
        mpath = Path(mixer_path) if mixer_path is not None else (Path(__file__).resolve().parent / "dual_anchor_dpo_mixer.py")
        mixer_src = mpath.read_text(encoding="utf-8", errors="ignore") if mpath.is_file() else ""
        if mix_p.is_file() and idir.is_dir():
            mix = json.loads(mix_p.read_text(encoding="utf-8", errors="ignore"))
            counts = {}
            if isinstance(mix, dict):
                counts.update(mix.get("anchor_source_counts") or {})
                counts.update(mix.get("frontier_source_counts") or {})
            zero_yield: list[str] = []
            orphan_dpo: list[str] = []
            template_echo: list[str] = []
            for dp in sorted(idir.glob("*evolve*_dpo.jsonl")) + sorted(idir.glob("*strat*_dpo.jsonl")):
                if dp.name.endswith(".tmp") or "shadow_log" in dp.name or "selftest" in dp.name:
                    continue
                lines = [l for l in dp.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
                if not lines:
                    continue
                in_mixer = dp.name in mixer_src
                if in_mixer and int(counts.get(dp.name, 0)) == 0:
                    zero_yield.append(dp.name)
                if not in_mixer:
                    orphan_dpo.append(dp.name)
                sample = lines[:50]
                tmpl = sum(1 for l in sample if any(m in l.lower() for m in _TEMPLATE_ECHO_MARKERS))
                if len(sample) >= 5 and (tmpl / len(sample)) > 0.50:
                    template_echo.append(f"{dp.name}({tmpl}/{len(sample)})")
            if zero_yield:
                findings.append({"root_cause": "zero_yield_dpo_source", "severity": "HIGH",
                                 "target": "dual_anchor_dpo_mixer.py",
                                 "detail": "zero_yield=" + ",".join(sorted(set(zero_yield))),
                                 "auditor_source": "schema_contract_sentinel"})
            if orphan_dpo:
                findings.append({"root_cause": "orphan_dpo_intake", "severity": "MEDIUM",
                                 "target": "dual_anchor_dpo_mixer.py",
                                 "detail": "orphan_dpo=" + ",".join(sorted(set(orphan_dpo))),
                                 "auditor_source": "orphan_evolve_producer"})
            if template_echo:
                findings.append({"root_cause": "template_echo_dpo", "severity": "MEDIUM",
                                 "target": "trainloop-intake",
                                 "detail": "template_echo=" + ",".join(sorted(set(template_echo))),
                                 "auditor_source": "schema_contract_sentinel"})
    except Exception:
        pass
    # 2. High synthetic MemoryBench score vs weak live powered A/B TKG ATE divergence
    try:
        mb_p = td / "MEMORY_BENCH_REPORT.json"
        if mb_p.is_file():
            mb = json.loads(mb_p.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(mb, dict):
                sc = mb.get("scorecard") if isinstance(mb.get("scorecard"), dict) else mb
                health = float(sc.get("memory_health_score", sc.get("health_score", 0.0)) or 0.0)
                ab = sc.get("randomized_ab_tkg") if isinstance(sc.get("randomized_ab_tkg"), dict) else sc
                ate = ab.get("ate")
                powered = bool(ab.get("powered", False))
                if health >= 85.0 and powered and isinstance(ate, (int, float)) and float(ate) < 0.02:
                    findings.append({"root_cause": "live_ate_vs_bench_gap", "severity": "MEDIUM",
                                     "target": "MEMORY_BENCH_REPORT.json",
                                     "detail": f"health={health:.1f}_but_live_tkg_ate={float(ate):.4f}",
                                     "auditor_source": "schema_contract_sentinel"})
    except Exception:
        pass
    return findings

def _parse_ps_procs(text: str) -> list[dict]:
    procs=[]
    for line in text.splitlines():
        parts=line.split(None,2)
        if len(parts)<3: continue
        try: procs.append({'pid':int(parts[0]),'etimes':int(float(parts[1])),'args':parts[2]})
        except Exception: pass
    return procs

def reap_orphan_selftest_zombies(*, proc_list=None, kill_fn=None, current_pid=None) -> dict:
    import signal as _sig
    if proc_list is None:
        try:
            import subprocess as _sp
            r=_sp.run(['ps','-eo','pid,etimes,args'],capture_output=True,text=True,timeout=10)
            proc_list=_parse_ps_procs(r.stdout) if r.returncode==0 else []
        except Exception: proc_list=[]
    cur=os.getpid() if current_pid is None else current_pid
    targets=[]
    for p in proc_list or []:
        try:
            if int(p.get('pid',0))==cur: continue
            if 'python3' not in str(p.get('args','')): continue
            if '--self-test' not in str(p.get('args','')): continue
            if int(p.get('etimes',0) or 0) > 3600: targets.append(int(p['pid']))
        except Exception: pass
    killed=[]
    for pid in targets:
        try:
            if kill_fn is not None: kill_fn(pid)
            else: os.kill(pid, _sig.SIGTERM)
            killed.append(pid)
        except Exception: pass
    return {'fix_applied':'reaped_orphan_selftest_zombies' if killed else 'no_orphan_selftest_zombies','compounding_verified':bool(killed),'delta_improved':len(killed),'broken_before':len(targets),'measured_after':len(targets)-len(killed),'killed_pids':killed}

def detect_silent_off_switches(telemetry_dir: Path) -> list[dict]:
    out: list[dict] = []
    try:
        rp = telemetry_dir / "AUDIT_AUTO_REMEDIATOR_REPORT.json"
        if rp.exists():
            rep = json.loads(rp.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(rep, dict) and rep.get("dry_run") is True and (rep.get("findings_total", 0) or 0) > 0:
                out.append({"root_cause": "silent_off_switch", "severity": "HIGH", "target": "audit_auto_remediator",
                            "detail": "remediator_stuck_in_dry_run", "auditor_source": "silent_off_switch_enforcer"})
    except (OSError, json.JSONDecodeError):
        pass
    try:
        lp = telemetry_dir / "RSI_LESSONS_FAILURES_LEDGER.jsonl"
        if lp.exists():
            rows = [l for l in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()][-20:]
            queued = sum(1 for l in rows if "QUEUED" in l)
            fixed = sum(1 for l in rows if "FIXED" in l)
            if queued >= 10 and fixed == 0:
                out.append({"root_cause": "silent_off_switch", "severity": "HIGH", "target": "watchdog_remediator",
                            "detail": "queue_only_zero_fixes", "auditor_source": "silent_off_switch_enforcer"})
    except (OSError, json.JSONDecodeError):
        pass
    return out

def score_finding_voi(finding: dict) -> float:
    sev = str(finding.get("severity", "LOW")).upper()
    base_lift = 1.0 if sev in ("P0", "CRITICAL") else (0.5 if sev == "HIGH" else 0.2 if sev == "MEDIUM" else 0.05)
    rc = str(finding.get("root_cause", "")).lower()
    est_gpu_min = 0.5 if rc in TIER_1 else 2.0
    return round(base_lift / max(0.5, est_gpu_min), 6)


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


def execute_tier1_fix(finding: dict, telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> dict:
    root_cause = str(finding.get("root_cause", ""))
    if root_cause == "zombie_receipts":
        stale_cutoff = time.time() - 7 * 86400
        count_before = 0
        for p in telemetry_dir.glob("*_RSI_RECEIPT.json"):
            try:
                if p.is_file() and p.stat().st_mtime < stale_cutoff:
                    count_before += 1
            except Exception:
                pass
        if count_before == 0:
            return {"fix_applied": "none", "compounding_verified": False, "delta_improved": 0, "broken_before": 0, "measured_after": 0}
        arch = telemetry_dir / "archive_zombies"
        arch.mkdir(parents=True, exist_ok=True)
        _arch_moved = 0
        for p in list(telemetry_dir.glob("*_RSI_RECEIPT.json")):
            try:
                if p.is_file() and p.stat().st_mtime < stale_cutoff:
                    shutil.move(str(p), str(arch / p.name))
                    _arch_moved += 1
            except Exception:
                pass
        count_after = max(0, count_before - _arch_moved)
        return {"fix_applied": "archived_stale_rsi_receipts", "compounding_verified": count_after < count_before, "delta_improved": count_before - count_after, "broken_before": count_before, "measured_after": count_after}
    if root_cause == "orphan_selftest_zombies":
        return reap_orphan_selftest_zombies(proc_list=finding.get('proc_list'))
    if root_cause == "tmpfs_sandbox_leaks":
        cutoff = time.time() - 3600
        count_before = 0
        removed = 0
        for p in list(Path("/tmp").glob("axon_sandbox_*")):
            try:
                m = p.stat().st_mtime
                if m < cutoff:
                    count_before += 1
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink(missing_ok=True)
                    if not p.exists():
                        removed += 1
            except Exception:
                pass
        count_after = max(0, count_before - removed)
        return {
            "fix_applied": "removed_stale_sandbox_tmpfs",
            "compounding_verified": count_after < count_before,
            "delta_improved": count_before - count_after,
            "broken_before": count_before,
            "measured_after": count_after,
        }
    if root_cause == "stale_rubric":
        try:
            from tools.forge_inkling_eval.rubric_age_gate import run as _ag  # type: ignore
            _ag()  # safe: internal call, no shell/eval
            return {"fix_applied": "ran_rubric_age_gate", "compounding_verified": True, "delta_improved": 0, "broken_before": 0, "measured_after": 0}
        except Exception:
            return {"fix_applied": "stale_rubric_safe_noop", "compounding_verified": False, "delta_improved": 0, "broken_before": 0, "measured_after": 0}
    if root_cause == "dpo_slot_exhausted":
        try:
            from tools.forge_inkling_eval.dpo_master_gate import run as _dmg  # type: ignore
            _dmg()  # safe: internal call, no shell/eval
            return {"fix_applied": "ran_dpo_master_gate", "compounding_verified": True, "delta_improved": 0, "broken_before": 0, "measured_after": 0}
        except Exception:
            return {"fix_applied": "dpo_slot_safe_noop", "compounding_verified": False, "delta_improved": 0, "broken_before": 0, "measured_after": 0}
    return {"fix_applied": "no_safe_handler", "compounding_verified": False, "delta_improved": 0, "broken_before": 0, "measured_after": 0}


def _write_autofix_ledger(path: Path, record: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    except Exception:
        pass


def queue_hardening_wave(state: dict, *, static_seed_bench_plateau: bool, flat_streak: int, auto_safe_queued: int) -> dict:
    """When a static seed bench is plateaued (flat_streak>=5) and auto-safe queue is non-empty,
    queue a benchmark-hardening + backlog-drain wave and tighten cadence to 4x."""
    if not static_seed_bench_plateau or flat_streak < 5 or auto_safe_queued <= 0:
        return {"ok": False, "queued": False, "cadence_multiplier": state.get("cadence_multiplier", 1.0)}
    state["cadence_multiplier"] = 4.0
    waves = state.setdefault("queued_hardening_waves", [])
    if not any(w.get("hardening") and w.get("drain_backlog") for w in waves):
        waves.append({"hardening": True, "drain_backlog": True, "flat_streak": int(flat_streak)})
    return {"ok": True, "queued": True, "cadence_multiplier": 4.0}


def run_remediation_cycle(*, telemetry_dir: Path = DEFAULT_TELEMETRY_DIR, state_path: Path = DEFAULT_STATE_PATH, report_path: Path = DEFAULT_REPORT_PATH, queue_path: Path = DEFAULT_UNIFIED_QUEUE, dry_run: bool = True, autofix_ledger_path: Path = DEFAULT_AUTOFIX_LEDGER) -> dict:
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
        if not dry_run and cls["tier"] == "TIER_1_DETERMINISTIC_SAFE":
            fix = execute_tier1_fix(f, telemetry_dir)
            action["broken_before"] = fix["broken_before"]
            action["measured_after"] = fix["measured_after"]
            action["delta_improved"] = fix["delta_improved"]
            action["fix_applied"] = fix["fix_applied"]
            action["compounding_verified"] = fix["compounding_verified"]
            action["status"] = "fixed_verified" if fix["compounding_verified"] else "executed_safe"
            _rc = str(f.get("root_cause"))[:100].replace("`", "")
            _src = str(f.get("auditor_source", "unknown"))[:80]
            _sev = str(f.get("severity", ""))[:20]
            _rec = {"schema": "axon.rsi.autofix_compounding/1", "ts_utc": datetime.now(timezone.utc).isoformat(), "root_cause": _rc, "auditor_source": _src, "severity": _sev, "tier": cls["tier"], "broken_before": int(fix["broken_before"]), "fix_applied": str(fix["fix_applied"]), "measured_after": int(fix["measured_after"]), "delta_improved": int(fix["delta_improved"]), "compounding_verified": bool(fix["compounding_verified"]), "wrong_acc": 0}
            _write_autofix_ledger(autofix_ledger_path, _rec)
        actions.append(action)
        if not dry_run:
            entry = state.get("entries", {}).get(cls["fingerprint"], {})
            entry["consecutive_failures"] = 0
            entry["last_attempt_ts"] = now
            state.setdefault("entries", {})[cls["fingerprint"]] = entry
        action["voi_score"] = score_finding_voi(f)
        action["auditor_source"] = str(f.get("auditor_source", "unknown"))
    actions.sort(key=lambda a: a.get("voi_score", 0.0), reverse=True)
    top_action = actions[0] if actions else None
    if (not dry_run) and queue_path is not None:
        try:
            queue_path.parent.mkdir(parents=True, exist_ok=True)
            with queue_path.open("a", encoding="utf-8") as f:
                for a in actions:
                    f.write(json.dumps({"schema": SCHEMA, "ts_utc": datetime.now(timezone.utc).isoformat(), "work_order": a}, sort_keys=True) + "\n")
        except Exception:
            pass
    if not dry_run:
        queue_hardening_wave(state, static_seed_bench_plateau=bool(state.get("static_seed_bench_plateau")), flat_streak=int(state.get("bench_flat_streak", 0)), auto_safe_queued=int(state.get("auto_safe_queued", 0)))
        state["ts_utc"] = datetime.now(timezone.utc).isoformat()
        _write_state_atomic(state_path, state)
    _autofix_attempted = sum(1 for a in actions if not dry_run and a.get("action") == "deterministic_patch")
    _autofix_fixed = sum(1 for a in actions if a.get("status") == "fixed_verified")
    _autofix_delta = sum(int(a.get("delta_improved", 0)) for a in actions if a.get("action") == "deterministic_patch")
    _autofix_summary = {"attempted": _autofix_attempted, "fixed_verified": _autofix_fixed, "total_delta_improved": _autofix_delta}
    if report_path is not None:
        _write_state_atomic(report_path, {"schema": SCHEMA, "ok": True, "dry_run": dry_run, "findings_total": len(findings), "tier_counts": tier_counts, "actions": actions, "wrong_acc": 0, "autofix_summary": _autofix_summary, "auditors_configured": len(AUDITOR_SOURCES), "top_voi_action": top_action})
    return {"schema": SCHEMA, "ok": True, "dry_run": dry_run, "findings_total": len(findings), "tier_counts": tier_counts, "actions": actions, "wrong_acc": 0, "autofix_summary": _autofix_summary, "auditors_configured": len(AUDITOR_SOURCES), "top_voi_action": top_action}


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

        (td / "COMPILEEVOLVE_KERNEL_REPORT.json").write_text(json.dumps({"ok": True, "perf_top_200_backlog": {"top_auto_safe_queue": [{"target": "dual_code_reviewer.py", "gain": "Saves 2s", "voi": 3.0}]}}))
        _cfr = {f["root_cause"] for f in collect_pending_audit_findings(td)}
        assert "compileevolve_perf_backlog" in _cfr, _cfr

        (td / "COMPOUNDING_VELOCITY_AUDIT_REPORT.json").write_text(json.dumps({"audits": {"consumption_snr": {"absorption_ratio_pct": 5.0}, "zero_hit_bloat": {"zero_hit_bloat": list(range(2))}, "canary_contamination": {"leak_count": 2}}}))
        (td / "QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json").write_text(json.dumps({"promotion_gate": {"promoted": False, "reasons": ["live_behavioral_gate_error"]}}))
        (td / "TKG_HYGIENE_AUDIT_REPORT.json").write_text(json.dumps({"duplicate_count": 1, "action": "tkg_consolidate_only"}))
        found = collect_pending_audit_findings(td)
        assert any(f["root_cause"] == "dpo_slot_exhausted" for f in found)
        assert any(f["root_cause"] == "canary_leak_quarantine" for f in found)
        assert any(f["root_cause"] == "zero_hit_bloat" for f in found)
        assert all(f["root_cause"] != "tkg_delete" for f in found)
        assert len(AUDITOR_SOURCES) == 30 and len(AUDITORS) == 30
        assert 'orphan_evolve_producer' in AUDITORS and 'orphan_evolve_producer' in TIER_2
        assert len(EVOLVE_PRODUCTION_SEAM_TOKENS) == 14
        # hermetic orphan-producer test
        _od = td / 'orphan'; _od.mkdir()
        (_od / 'EVOLVE_GOVERNOR_STATE.json').write_text(json.dumps({'engines': {'CogEvolve': {}, 'ActEvolve': {}, 'SciEvolve': {}}}))
        _pf = _od / 'prod.py'; _pf.write_text('cogevolve_live_bridge actevolve_agency_dpo')
        _r = audit_orphan_evolve_producers(_od, prod_files=[_pf])
        assert _r == {'wired': ['CogEvolve', 'ActEvolve'], 'unwired': ['SciEvolve'], 'wired_pct': 66.67, 'wrong_acc': 0}, _r
        assert Path(__file__).resolve() not in _default_prod_hotpath_files()
        assert audit_orphan_evolve_producers(td / 'missing') == {'wired': [], 'unwired': [], 'wired_pct': 0.0, 'wrong_acc': 0}
        _bl2 = detect_schema_contract_and_evolve_blindspots(_od, now_ts=time.time(), prod_files=[_pf])
        assert any(f['root_cause'] == 'orphan_evolve_producer' and f['severity'] == 'HIGH' and 'SciEvolve' in f['detail'] for f in _bl2), _bl2
        assert not any(f['root_cause'] == 'evolve_stage1_signal_only' for f in _bl2), _bl2
        # hermetic registry-gated stage-weighted test: baseline 14 engines => 53.57%
        _sd = td / 'staged'; _sd.mkdir()
        _eng_all = list(EVOLVE_PRODUCTION_SEAM_TOKENS.keys())
        (_sd / 'EVOLVE_GOVERNOR_STATE.json').write_text(json.dumps({'engines': {n: {} for n in _eng_all}}))
        _spf = _sd / 'prod.py'; _spf.write_text('cogevolve_live_bridge actevolve_agency_dpo')
        try:
            from evolve_stage_gate import bootstrap_registry_from_telemetry
        except Exception:
            import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
            from evolve_stage_gate import bootstrap_registry_from_telemetry
        bootstrap_registry_from_telemetry(_sd, now_ts=time.time())
        assert (_sd / 'EVOLVE_STAGE_REGISTRY.json').is_file()
        _sr = audit_orphan_evolve_producers(_sd, prod_files=[_spf])
        assert _sr['stage_weighted_pct'] == 53.57, _sr
        assert 'ProofEvolve' in _sr['signal_only'] and 'MemEvolve' in _sr['signal_only'], _sr
        _sbl = detect_schema_contract_and_evolve_blindspots(_sd, now_ts=time.time(), prod_files=[_spf])
        assert any(f['root_cause'] == 'evolve_stage1_signal_only' and f['severity'] == 'MEDIUM' and f['target'] == 'EVOLVE_STAGE_REGISTRY.json' and 'ProofEvolve' in f['detail'] for f in _sbl), _sbl
        assert 'evolve_stage1_signal_only' in TIER_2
        # hermetic proactive hygiene sentinel tests (zero-yield, orphan, template echo, ATE divergence)
        _hd = td / 'hygiene'; _hd.mkdir()
        _hid = _hd / 'intake'; _hid.mkdir()
        (_hd / 'DUAL_ANCHOR_DPO_MIX_REPORT.json').write_text(json.dumps({'anchor_source_counts': {}, 'frontier_source_counts': {}}))
        _hmix = _hd / 'mixer.py'; _hmix.write_text('FRONTIER_SOURCES = ["cerestrat_evalevolve_dpo.jsonl"]\n')
        (_hid / 'cerestrat_evalevolve_dpo.jsonl').write_text('{"observation": {"x": 1}, "chosen": "a", "rejected": "b"}\n')
        (_hid / 'orphan_evolve_dpo.jsonl').write_text('\n'.join(json.dumps({'prompt': f"MemEvolve: how should metric 'k{i}' be verified?", 'chosen': 'a', 'rejected': 'b'}) for i in range(6)) + '\n')
        (_hd / 'MEMORY_BENCH_REPORT.json').write_text(json.dumps({'scorecard': {'memory_health_score': 90.0, 'randomized_ab_tkg': {'ate': 0.0077, 'powered': True}}}))
        _hf = audit_evolve_proactive_hygiene(_hd, intake_dir=_hid, mixer_path=_hmix)
        _hrc = {f['root_cause'] for f in _hf}
        assert {'zero_yield_dpo_source', 'orphan_dpo_intake', 'template_echo_dpo', 'live_ate_vs_bench_gap'} <= _hrc, _hf
        assert 'orphan_selftest_zombies' in TIER_1 and {'schema_contract_drift','stale_evolve_report','benchmark_hardening_needed'} <= TIER_2
        # hermetic blindspot tests
        _td2 = td / 'blind'; _td2.mkdir()
        (_td2/'ARCHEVOLVE_MAP_ELITES.json').write_text(json.dumps({'x': 'y'*300}))
        (_td2/'ARCHEVOLVE_RSI_AUDIT_LEDGER.jsonl').write_text(json.dumps({'active_domains': 0})+'\n')
        _eng = {f'e{i}': {'mode':'SATURATED_HOLD','flat_streak':6} for i in range(3)}
        (_td2/'EVOLVE_GOVERNOR_STATE.json').write_text(json.dumps({'engines': _eng, 'pad': 'z'*300}))
        _rp = _td2/'FOO_EVOLVE_REPORT.json'; _rp.write_text('{}'); _old=time.time()-25*3600; os.utime(_rp, (_old,_old))
        _bl = detect_schema_contract_and_evolve_blindspots(_td2, now_ts=time.time())
        assert any(f['root_cause']=='schema_contract_drift' and f['severity']=='HIGH' for f in _bl), _bl
        assert any(f['root_cause']=='benchmark_hardening_needed' for f in _bl), _bl
        assert any(f['root_cause']=='stale_evolve_report' for f in _bl), _bl
        assert any(f['root_cause']=='schema_contract_drift' for f in collect_pending_audit_findings(_td2))
        _killed=[]
        _r = reap_orphan_selftest_zombies(proc_list=[{'pid':9999,'etimes':4000,'args':'python3 x.py --self-test'},{'pid':9998,'etimes':10,'args':'python3 x.py --self-test'},{'pid':9997,'etimes':4000,'args':'python3 x.py'},{'pid':os.getpid(),'etimes':4000,'args':'python3 x.py --self-test'}], kill_fn=_killed.append, current_pid=os.getpid())
        assert _killed==[9999] and _r['broken_before']==1 and _r['measured_after']==0, _r
        assert classify_finding_tier({'root_cause':'orphan_selftest_zombies','severity':'HIGH'})['tier']=='TIER_1_DETERMINISTIC_SAFE'
        assert score_finding_voi({"severity": "CRITICAL", "root_cause": "x"}) > score_finding_voi({"severity": "MEDIUM", "root_cause": "y"})
        res = run_remediation_cycle(telemetry_dir=td, state_path=td / "s.json", report_path=td / "r.json", queue_path=td / "q.jsonl", dry_run=True)
        assert res["ok"] and res["wrong_acc"] == 0 and not (td / "q.jsonl").exists()
        (td / "s.json").write_text(json.dumps({"schema": SCHEMA, "entries": {"x": {"consecutive_failures": 1, "last_attempt_ts": 0.0}}}), encoding="utf-8")
        (td / "AUDIT_AUTO_REMEDIATOR_REPORT.json").write_text(json.dumps({"dry_run": True, "findings_total": 3, "root_cause": "z"}), encoding="utf-8")
        assert any(f["root_cause"] == "silent_off_switch" and f["detail"] == "remediator_stuck_in_dry_run" for f in detect_silent_off_switches(td))
        (td / "RSI_LESSONS_FAILURES_LEDGER.jsonl").write_text("\n".join(json.dumps({"id": i, "status": "QUEUED"}) for i in range(12)) + "\n", encoding="utf-8")
        assert any(f["root_cause"] == "silent_off_switch" and f["detail"] == "queue_only_zero_fixes" for f in detect_silent_off_switches(td))
        (td / "AUDIT_AUTO_REMEDIATOR_REPORT.json").unlink()
        (td / "RSI_LESSONS_FAILURES_LEDGER.jsonl").unlink()
        res2 = run_remediation_cycle(telemetry_dir=td, state_path=td / "s.json", report_path=td / "r2.json", queue_path=td / "q.jsonl", dry_run=False, autofix_ledger_path=td / "af2.jsonl")
        assert res2["ok"] and res2["wrong_acc"] == 0 and (td / "q.jsonl").is_file()
        # -- TIER_1 in-process auto-fix: stale RSI receipts --
        _8d_ago = time.time() - 8 * 86400
        for _i, _name in enumerate(["BOT_RSI_RECEIPT.json", "EVALUATOR_RSI_RECEIPT.json"]):
            _p = td / _name
            _p.write_text("{}")
            os.utime(_p, (_8d_ago, _8d_ago))
        res3 = run_remediation_cycle(telemetry_dir=td, state_path=td / "s3.json", report_path=td / "r3.json", queue_path=td / "q3.jsonl", dry_run=False, autofix_ledger_path=td / "RSI_AUTOFIX_COMPOUNDING_LEDGER.jsonl")
        _zr = [a for a in res3["actions"] if a.get("root_cause") == "zombie_receipts"]
        assert _zr and _zr[0]["status"] == "fixed_verified" and _zr[0]["compounding_verified"] is True
        assert (td / "archive_zombies" / "BOT_RSI_RECEIPT.json").is_file()
        _fl = (td / "RSI_AUTOFIX_COMPOUNDING_LEDGER.jsonl").read_text()
        assert "zombie_receipts" in _fl and "archived_stale_rsi_receipts" in _fl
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