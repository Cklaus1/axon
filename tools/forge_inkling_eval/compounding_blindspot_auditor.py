#!/usr/bin/env python3
"""Compounding blindspot audits (CPU-only, stdlib, fail-soft)."""
import json, os, subprocess
from collections import Counter
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
SCHEMA = 'axon.forge.compounding_blindspot_auditor/1'
DEFAULT_TELEMETRY_DIR = Path('/var/lib/axon-forge/telemetry')
DEFAULT_MASTER_DPO = Path('/var/lib/axon-forge/trainloop-intake/cereworld_35b_loopgate_dpo_master.jsonl')
DEFAULT_REPORT_OUT = DEFAULT_TELEMETRY_DIR / 'COMPOUNDING_BLINDSPOT_AUDIT_REPORT.json'

def _rows(path):
    try:
        return [json.loads(l) for l in Path(path).read_text(errors='replace').splitlines() if l.strip()]
    except Exception:
        return []

def _ok(**kw):
    d = {'schema': SCHEMA, 'wrong_acc': 0}; d.update(kw); return d

def audit_dpo_length_bias(master_dpo_path: Path = DEFAULT_MASTER_DPO) -> dict:
    rows = [r for r in _rows(master_dpo_path) if isinstance(r, dict) and r.get('chosen') and r.get('rejected')]
    n = len(rows)
    mc = round(sum(len(str(r['chosen'])) for r in rows) / n, 2) if n else 0.0
    mr = round(sum(len(str(r['rejected'])) for r in rows) / n, 2) if n else 0.0
    ratio = round(mc / mr, 4) if mr else 0.0
    longer = round(100.0 * sum(1 for r in rows if len(str(r['chosen'])) > len(str(r['rejected']))) / n, 2) if n else 0.0
    alert = bool(n > 0 and (longer > 70.0 or ratio > 1.8))
    return _ok(ok=not alert, total_pairs=n, mean_chosen_chars=mc, mean_rejected_chars=mr,
               length_ratio=ratio, chosen_longer_pct=longer, length_bias_alert=alert)

def audit_crash_coredump_storm(crash_dir: Path = Path('/var/crash'), *, failed_units: list[str] | None = None) -> dict:
    files = []
    try:
        files = [p for p in Path(crash_dir).glob('*.crash') if p.is_file()]
    except Exception:
        files = []
    total_mb = round(sum(p.stat().st_size for p in files if p.exists()) / 1e6, 2) if files else 0.0
    if failed_units is None:
        try:
            r = subprocess.run(['systemctl', '--failed', '--no-legend'], capture_output=True, text=True, timeout=3)
            failed_units = [l for l in r.stdout.splitlines() if l.strip()] if r.returncode == 0 else []
        except Exception:
            failed_units = []
    fc = len(failed_units or [])
    storm = bool(len(files) > 10 or fc > 5 or total_mb > 250.0)
    return _ok(ok=not storm, crash_files=len(files), total_mb=total_mb, failed_count=fc,
               failed_units=list(failed_units or [])[:20], crash_storm=storm)

def audit_repeat_error_retention(receipts_path: Path = DEFAULT_TELEMETRY_DIR / 'micode_first_receipts.jsonl', *, window: int = 100) -> dict:
    rows = [r for r in _rows(receipts_path) if isinstance(r, dict) and r.get('event') == 'micode_run'][-window:]
    sigs = []
    for r in rows:
        if r.get('local_resolved') is False or int(r.get('attempts') or 0) > 1:
            err = str(r.get('error') or r.get('attempt_1_error') or r.get('detail') or '')[:60]
            sigs.append(f"{r.get('domain', 'unknown')}:{err}")
    cnt = Counter(sigs)
    repeats = sum(c - 1 for c in cnt.values() if c > 1)
    rate = round(100.0 * repeats / len(sigs), 2) if sigs else 0.0
    alert = bool(rate > 25.0 and repeats > 0)
    return _ok(ok=not alert, window=len(rows), error_rows=len(sigs), unique_sigs=len(cnt),
               repeat_count=repeats, repeat_error_rate_pct=rate,
               top_repeat_signatures=[{'signature': s, 'count': c} for s, c in cnt.most_common(3)],
               repeat_alert=alert)

def audit_prm_calibration(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> dict:
    try:
        cal = json.loads((Path(telemetry_dir) / 'REVIEW_DISTILL_CALIBRATION_REPORT.json').read_text())
        sub = cal.get('calibration') if isinstance(cal.get('calibration'), dict) else cal
        auc = float(sub.get('fused_auc', cal.get('prm_fused_auc', 0.0)) or 0.0)
        ece = float(sub.get('ece', cal.get('ece', 0.0)) or 0.0)
    except Exception:
        auc, ece = 0.0, 0.0
    alert = bool(auc and (auc < 0.70 or ece > 0.10))
    return _ok(ok=not alert, prm_fused_auc=auc, ece=ece, prm_calibration_alert=alert)

def audit_seam_invariants(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> dict:
    try:
        seam = json.loads((Path(telemetry_dir) / 'WHOLE_SYSTEM_SEAM_AUDIT_REPORT.json').read_text())
        passed, total = int(seam.get('passed_count', seam.get('seam_passed', 0)) or 0), int(seam.get('total_invariants', seam.get('seam_total', 0)) or 0)
    except Exception:
        passed, total = 0, 0
    alert = bool(total > 0 and passed < total)
    return _ok(ok=not alert, passed_count=passed, total_invariants=total, seam_alert=alert)

def audit_adapter_staleness(telemetry_dir: Path = DEFAULT_TELEMETRY_DIR, *, max_age_h: float = 24.0) -> dict:
    import time
    p = Path(telemetry_dir) / 'ACTIVE_ADAPTER.sha256'
    age_h = None
    try:
        age_h = round((time.time() - p.stat().st_mtime) / 3600.0, 2)
    except Exception:
        pass
    alert = bool(age_h is not None and age_h > max_age_h)
    return _ok(ok=not alert, adapter_age_h=age_h, max_age_h=max_age_h, stale_alert=alert)

def run_all_audits(*, telemetry_dir=DEFAULT_TELEMETRY_DIR, master_dpo_path=DEFAULT_MASTER_DPO, crash_dir=Path('/var/crash'), out=DEFAULT_REPORT_OUT) -> dict:
    results = {
        'dpo_length_bias': audit_dpo_length_bias(master_dpo_path),
        'crash_coredump_storm': audit_crash_coredump_storm(crash_dir),
        'repeat_error_retention': audit_repeat_error_retention(Path(telemetry_dir) / 'micode_first_receipts.jsonl'),
        'prm_calibration': audit_prm_calibration(telemetry_dir),
        'seam_invariants': audit_seam_invariants(telemetry_dir),
        'adapter_staleness': audit_adapter_staleness(telemetry_dir),
    }
    report = _ok(ok=all(r.get('ok') for r in results.values()), audits=results)
    try:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=2, sort_keys=True))
    except Exception:
        pass
    return report

def _self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / 'dpo.jsonl').write_text(json.dumps({'chosen': 'x' * 100, 'rejected': 'y' * 10}) + '\n')
        assert audit_dpo_length_bias(p / 'dpo.jsonl')['length_bias_alert'] is True
        assert audit_dpo_length_bias(p / 'missing.jsonl')['total_pairs'] == 0
        assert audit_crash_coredump_storm(p, failed_units=[])['crash_storm'] is False
        (p / 'r.jsonl').write_text('\n'.join(json.dumps({'event': 'micode_run', 'local_resolved': False, 'attempts': 2, 'domain': 'x', 'error': 'boom'}) for _ in range(4)))
        assert audit_repeat_error_retention(p / 'r.jsonl')['repeat_count'] == 3
        assert audit_prm_calibration(p)['ok'] is True and audit_seam_invariants(p)['ok'] is True
        assert audit_adapter_staleness(p)['adapter_age_h'] is None
    print('compounding_blindspot_auditor self-test: PASS')
    return 0

if __name__ == '__main__':
    import argparse, sys
    ap = argparse.ArgumentParser(); ap.add_argument('--self-test', action='store_true'); ap.add_argument('--run-live', action='store_true')
    a = ap.parse_args()
    if a.self_test: sys.exit(_self_test())
    if a.run_live: print(json.dumps(run_all_audits(), indent=2)); sys.exit(0)
    ap.print_help(); sys.exit(2)
