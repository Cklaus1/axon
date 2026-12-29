#!/usr/bin/env python3
"""Blue/Green Dual-GPU Leapfrog Promotion Gate (Option D)."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

SCHEMA = 'axon.forge.dual_gpu_bluegreen_leapfrog/1'
MIN_SOAK_HOURS = 24.0


def evaluate_leapfrog_eligibility(
    *,
    primary_manifest_sha: str,
    secondary_manifest_sha: str,
    primary_soak_hours: float,
    canary_vault_ok: bool,
    primary_wrong_acc: int = 0,
) -> dict:
    in_sync = primary_manifest_sha == secondary_manifest_sha
    if in_sync:
        return {
            'schema': SCHEMA, 'ok': True, 'in_sync': True,
            'eligible_to_promote_secondary': False,
            'reasons': ['already_in_sync'], 'wrong_acc': 0,
        }
    reasons: list[str] = []
    if not canary_vault_ok:
        reasons.append('canary_vault_not_ok')
    if primary_wrong_acc != 0:
        reasons.append('primary_wrong_acc_gt_0')
    if primary_soak_hours < MIN_SOAK_HOURS:
        reasons.append('soak_hours_lt_24')
    return {
        'schema': SCHEMA, 'ok': not reasons, 'in_sync': False,
        'eligible_to_promote_secondary': not reasons,
        'reasons': reasons,
        'wrong_acc': primary_wrong_acc,
    }


def _run_self_test() -> int:
    in_sync = evaluate_leapfrog_eligibility(
        primary_manifest_sha='A', secondary_manifest_sha='A',
        primary_soak_hours=0.0, canary_vault_ok=False)
    assert in_sync['in_sync'] and not in_sync['eligible_to_promote_secondary']
    assert in_sync['reasons'] == ['already_in_sync']

    blocked = evaluate_leapfrog_eligibility(
        primary_manifest_sha='A', secondary_manifest_sha='B',
        primary_soak_hours=12.0, canary_vault_ok=True, primary_wrong_acc=0)
    assert not blocked['ok'] and not blocked['eligible_to_promote_secondary']
    assert 'soak_hours_lt_24' in blocked['reasons']

    canary_fail = evaluate_leapfrog_eligibility(
        primary_manifest_sha='A', secondary_manifest_sha='B',
        primary_soak_hours=48.0, canary_vault_ok=False)
    assert not canary_fail['ok'] and 'canary_vault_not_ok' in canary_fail['reasons']

    eligible = evaluate_leapfrog_eligibility(
        primary_manifest_sha='A', secondary_manifest_sha='B',
        primary_soak_hours=24.0, canary_vault_ok=True, primary_wrong_acc=0)
    assert eligible['ok'] and eligible['eligible_to_promote_secondary']
    assert eligible['reasons'] == []
    print(json.dumps({'schema': SCHEMA, 'ok': True, 'cases': 4, 'wrong_acc': 0}))
    return 0


def _read_json_safe(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _receipt_age_hours(rec: dict, path: Path) -> float:
    from datetime import datetime, timezone
    for k in ('verified_live_utc', 'ts_utc', 'generated_at'):
        v = rec.get(k)
        if isinstance(v, str) and v:
            try:
                dt = datetime.fromisoformat(v.replace('Z', '+00:00'))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0)
            except Exception:
                pass
    try:
        import time
        return max(0.0, (time.time() - path.stat().st_mtime) / 3600.0)
    except OSError:
        return 0.0


def run_live(
    *,
    telemetry_dir: Path = Path('/var/lib/axon-forge/telemetry'),
    stage_dir: Path = Path('/var/lib/axon-forge/stage/cere-artifacts'),
) -> dict:
    tel = Path(telemetry_dir)
    g0_path = tel / 'CERED_GPU0_V5_CUTOVER_RECEIPT.json'
    g1_path = tel / 'CERED_GPU1_V5_CUTOVER_RECEIPT.json'
    g0 = _read_json_safe(g0_path)
    g1 = _read_json_safe(g1_path)
    v5_sha_file = stage_dir / 'qwen4-35b-a3b-cerepack-v5-cyber-grpo-v1-l15-top24-pure-staged' / 'manifest.sha256'
    fallback_sha = v5_sha_file.read_text(encoding='utf-8').strip().split()[0] if v5_sha_file.is_file() else ''
    primary_sha = str(g0.get('manifest_sha256') or fallback_sha)
    secondary_sha = str(g1.get('manifest_sha256') or '')
    soak_h = round(_receipt_age_hours(g0, g0_path), 2) if g0_path.is_file() else 0.0
    seam = _read_json_safe(tel / 'WHOLE_SYSTEM_SEAM_AUDIT_REPORT.json')
    vel = _read_json_safe(tel / 'COMPOUNDING_VELOCITY_AUDIT_REPORT.json')
    leaks = int(((vel.get('audits') or {}).get('canary_contamination') or {}).get('leak_count', 1)) if vel else 1
    canary_vault_ok = bool(seam.get('ok') is True and leaks == 0)
    primary_wrong_acc = int(g0.get('wrong_acc', 1)) if g0 else 1
    res = evaluate_leapfrog_eligibility(
        primary_manifest_sha=primary_sha,
        secondary_manifest_sha=secondary_sha,
        primary_soak_hours=soak_h,
        canary_vault_ok=canary_vault_ok,
        primary_wrong_acc=primary_wrong_acc,
    )
    res.update({
        'primary_manifest_sha': primary_sha,
        'secondary_manifest_sha': secondary_sha,
        'primary_soak_hours': soak_h,
        'canary_vault_ok': canary_vault_ok,
    })
    out = tel / 'DUAL_GPU_BLUEGREEN_LEAPFROG_REPORT.json'
    tel.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description='Blue/Green Dual-GPU Leapfrog Promotion Gate')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--run-live', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        return _run_self_test()
    if args.run_live:
        res = run_live()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get('in_sync') or res.get('ok') else 1
    parser.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())