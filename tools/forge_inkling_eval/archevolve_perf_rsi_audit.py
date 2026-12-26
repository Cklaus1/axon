"""ArchEvolve Perf & RSI Loop Audit (Layer A + B).

Hermetic, deterministic audit over archive / priors / synth ledger data.
No I/O in the core function; callers load files and pass parsed data.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

SCHEMA = 'axon.archevolve_perf_rsi_audit/1'
SEVERITY_ORDER = ('critical', 'high', 'medium', 'low')
AUTO_FIX_SEVERITIES = frozenset({'critical', 'high', 'medium'})

DEFAULT_ARCHIVE_PATH = Path('/var/lib/axon-forge/telemetry/ARCHEVOLVE_MAP_ELITES.json')
DEFAULT_PRIORS_PATH = Path('/var/lib/axon-forge/telemetry/ARCHEVOLVE_SIM2REAL_PRIORS.json')
DEFAULT_SYNTH_LEDGER = Path('/var/lib/axon-forge/telemetry/archevolve_llm_synth_ledger.jsonl')
DEFAULT_AUDIT_LEDGER = Path('/var/lib/axon-forge/telemetry/ARCHEVOLVE_RSI_AUDIT_LEDGER.jsonl')

# Recent window for denovo rows: last N rows that look like denovo attempts.
_RECENT_DENOVO_LIMIT = 20


def _as_dict(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _as_list(v: Any) -> list:
    return v if isinstance(v, list) else []


def _is_denovo(row: dict) -> bool:
    if not isinstance(row, dict):
        return False
    # Explicit flags take precedence.
    for k in ('denovo', 'is_denovo', 'de_novo'):
        if k in row:
            return bool(row[k])
    kind = str(row.get('kind') or row.get('type') or row.get('mode') or '').lower()
    if 'denovo' in kind or 'de_novo' in kind or 'de-novo' in kind:
        return True
    # Rows with a prompt / generated flag and no parent are denovo-ish.
    if row.get('parent_sha') in (None, '') and ('prompt' in row or 'generated' in row):
        return True
    return False


def _compiled(row: dict) -> bool:
    for k in ('compiled', 'compile_ok', 'compile_success', 'success'):
        if k in row:
            return bool(row[k])
    status = str(row.get('status') or row.get('result') or '').lower()
    if status in ('compiled', 'ok', 'success', 'pass', 'passed'):
        return True
    if status in ('failed', 'fail', 'error', 'compile_error'):
        return False
    return bool(row.get('sha') or row.get('commit_sha')) and 'error' not in str(row.get('error') or '').lower()


def _finding(fid, severity, category, title, why, layer, fix_prompt, verify_cmd):
    return {
        'id': fid,
        'severity': severity,
        'category': category,
        'title': title,
        'why': why,
        'remediation_layer': layer,
        'fix_prompt': fix_prompt,
        'verify_cmd': verify_cmd,
    }


def audit_archevolve_health(archive_data: dict, priors_data: dict | None, synth_rows: list[dict], *, now_ts: float | None = None, baseline_mut_per_min: float = 25.0) -> dict:
    if now_ts is None:
        now_ts = time.time()
    archive_data = _as_dict(archive_data)
    synth_rows = [r for r in _as_list(synth_rows) if isinstance(r, dict)]

    # --- domains ---
    domains_raw = archive_data.get('domains') or archive_data.get('domain_scores') or archive_data.get('elites') or {}
    domains: dict[str, Any] = {}
    if isinstance(domains_raw, dict):
        domains = domains_raw
    elif isinstance(domains_raw, list):
        for d in domains_raw:
            if isinstance(d, dict) and d.get('name'):
                domains[str(d['name'])] = d
    active_domains = len(domains)

    # stage3 coverage
    stage3 = 0
    for v in domains.values():
        if isinstance(v, dict):
            if v.get('stage3') is True or str(v.get('stage') or '').lower() in ('stage3', 'stage_3', '3') or v.get('stage3_covered') is True:
                stage3 += 1
        elif v is True:
            stage3 += 1
    # Also accept top-level explicit counts if present.
    if 'stage3_domains_covered' in archive_data:
        try:
            stage3 = int(archive_data['stage3_domains_covered'])
        except Exception:
            pass
    if 'active_domains' in archive_data:
        try:
            active_domains = int(archive_data['active_domains'])
        except Exception:
            pass

    # --- bandit arms ---
    arms = archive_data.get('bandit_arms') or archive_data.get('arms') or []
    if isinstance(arms, dict):
        bandit_arm_count = len(arms)
    elif isinstance(arms, list):
        bandit_arm_count = len(arms)
    elif isinstance(archive_data.get('bandit_arm_count'), (int, float)):
        bandit_arm_count = int(archive_data['bandit_arm_count'])
    else:
        bandit_arm_count = 0

    # --- evaluated SHAs ---
    evaluated = archive_data.get('evaluated_shas') or archive_data.get('evaluated') or archive_data.get('shas') or []
    if isinstance(evaluated, dict):
        evaluated_shas_count = len(evaluated)
    elif isinstance(evaluated, list):
        evaluated_shas_count = len(evaluated)
    elif isinstance(archive_data.get('evaluated_shas_count'), (int, float)):
        evaluated_shas_count = int(archive_data['evaluated_shas_count'])
    else:
        evaluated_shas_count = 0

    # --- throughput ---
    last_mut_per_min = 0.0
    for k in ('last_mut_per_min', 'mut_per_min', 'throughput_mut_per_min'):
        if isinstance(archive_data.get(k), (int, float)):
            last_mut_per_min = float(archive_data[k])
            break

    # --- priors age ---
    priors_age_hours = None
    if isinstance(priors_data, dict) and priors_data:
        ts = priors_data.get('generated_at_ts') or priors_data.get('updated_at_ts') or priors_data.get('timestamp') or priors_data.get('ts')
        if isinstance(ts, (int, float)):
            priors_age_hours = max(0.0, (now_ts - float(ts)) / 3600.0)
        elif isinstance(priors_data.get('generated_at'), str):
            priors_age_hours = None  # unparseable -> treat as stale below via missing ts
    priors_missing = not isinstance(priors_data, dict) or not priors_data or priors_age_hours is None

    # --- denovo compile rate (recent) ---
    denovo_rows = [r for r in synth_rows if _is_denovo(r)][-_RECENT_DENOVO_LIMIT:]
    denovo_compile_rate = None
    if denovo_rows:
        denovo_compile_rate = sum(1 for r in denovo_rows if _compiled(r)) / len(denovo_rows)

    # --- stalled domains: score <= 0 ---
    stalled_domains: list[str] = []
    for name, v in domains.items():
        score = None
        if isinstance(v, dict):
            for k in ('score', 'best_score', 'fitness'):
                if isinstance(v.get(k), (int, float)):
                    score = float(v[k]); break
        if score is not None and score <= 0:
            stalled_domains.append(str(name))
    stalled_domains.sort()

    findings: list[dict] = []

    # Priors stale / missing -> high, A
    if priors_missing or (priors_age_hours is not None and priors_age_hours > 12):
        age_str = 'missing' if priors_missing else f'{priors_age_hours:.1f}h'
        findings.append(_finding(
            'priors_stale', 'high', 'priors',
            'Sim2real priors stale or missing',
            f'Priors age is {age_str} (threshold >12h); downstream decisions use outdated sim2real priors.',
            'A',
            'Refresh ARCHEVOLVE_SIM2REAL_PRIORS.json from the latest evaluated elites and re-run the sim2real prior fit.',
            'python3 -m tools.forge_inkling_eval.archevolve_perf_rsi_audit --check-priors',
        ))

    # Denovo compile rate
    if denovo_compile_rate is not None and len(denovo_rows) >= 2 and denovo_compile_rate < 0.50:
        findings.append(_finding(
            'denovo_compile_rate_low', 'critical', 'denovo',
            'Denovo compile rate below 0.50',
            f'Recent denovo compile rate is {denovo_compile_rate:.2f} over {len(denovo_rows)} attempts (< 0.50).',
            'B',
            'Diagnose denovo synthesis failures, tighten generation constraints, and add compile-feedback repair for denovo candidates.',
            'python3 -m pytest tests/test_archevolve_perf_rsi_audit.py -q',
        ))

    # Throughput
    if last_mut_per_min > 0 and last_mut_per_min < baseline_mut_per_min * 0.80:
        findings.append(_finding(
            'throughput_low', 'high', 'throughput',
            'Mutation throughput below 80% of baseline',
            f'last_mut_per_min={last_mut_per_min:.2f} < 0.80 * baseline {baseline_mut_per_min:.2f}.',
            'B',
            'Profile the mutation pipeline, remove bottlenecks, and restore throughput toward baseline.',
            'python3 -m pytest tests/test_archevolve_perf_rsi_audit.py -q',
        ))

    # Bandit arms
    if bandit_arm_count > 60:
        findings.append(_finding(
            'bandit_arms_excessive', 'high', 'bandit',
            'Bandit arm count exceeds 60',
            f'bandit_arm_count={bandit_arm_count} > 60; exploration is diluted.',
            'B',
            'Prune underperforming bandit arms and consolidate similar arms to <= 60.',
            'python3 -m pytest tests/test_archevolve_perf_rsi_audit.py -q',
        ))

    # Stage3 coverage
    if active_domains >= 10 and stage3 < active_domains and (stage3 / active_domains if active_domains else 1.0) < 0.25:
        findings.append(_finding(
            'stage3_coverage_low', 'medium', 'stage3',
            'Stage3 domain coverage below 25%',
            f'stage3_domains_covered={stage3} of active_domains={active_domains} (< 25%).',
            'B',
            'Schedule stage3 evaluation for uncovered active domains, prioritising highest-value domains first.',
            'python3 -m pytest tests/test_archevolve_perf_rsi_audit.py -q',
        ))

    # Stalled domains
    if stalled_domains:
        findings.append(_finding(
            'stalled_domains', 'medium', 'stalled',
            'Stalled domains with score <= 0',
            f'{len(stalled_domains)} domain(s) have score <= 0: {", ".join(stalled_domains[:10])}.',
            'A',
            f'Queue repair / re-seeding for stalled domains: {", ".join(stalled_domains[:10])}.',
            'python3 -m pytest tests/test_archevolve_perf_rsi_audit.py -q',
        ))

    # Deterministic severity ordering, stable by id within severity.
    findings.sort(key=lambda f: (SEVERITY_ORDER.index(f['severity']) if f['severity'] in SEVERITY_ORDER else 99, f['id']))

    return {
        'schema': SCHEMA,
        'now_ts': now_ts,
        'metrics': {
            'active_domains': active_domains,
            'stage3_domains_covered': stage3,
            'bandit_arm_count': bandit_arm_count,
            'evaluated_shas_count': evaluated_shas_count,
            'last_mut_per_min': last_mut_per_min,
            'priors_age_hours': priors_age_hours,
            'denovo_compile_rate': denovo_compile_rate,
            'stalled_domains': stalled_domains,
        },
        'findings': findings,
        'auto_fix': [f for f in findings if f['severity'] in AUTO_FIX_SEVERITIES],
    }


__all__ = ['SCHEMA', 'SEVERITY_ORDER', 'AUTO_FIX_SEVERITIES', 'DEFAULT_ARCHIVE_PATH', 'DEFAULT_PRIORS_PATH', 'DEFAULT_SYNTH_LEDGER', 'DEFAULT_AUDIT_LEDGER', 'audit_archevolve_health']
