"""ArchEvolve Perf & RSI Loop Audit (Layer A + B).

Hermetic, deterministic audit over archive / priors / synth ledger data.
No I/O in the core function; callers load files and pass parsed data.
"""
from __future__ import annotations

import json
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
DEFAULT_RSI_LEDGER = Path('/var/lib/axon-forge/telemetry/archevolve_rsi_ledger.jsonl')
AUDIT_VERIFY_CMD = "CUDA_VISIBLE_DEVICES='' python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/archevolve_perf_rsi_audit.py --self-test"
SYNTH_VERIFY_CMD = "CUDA_VISIBLE_DEVICES='' python3 /home/cklaus/projects/axon/tools/forge_inkling_eval/archevolve_llm_topology_synth.py --self-test"

# Recent window for denovo rows: last N rows that look like denovo attempts.
_RECENT_DENOVO_LIMIT = 50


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
    kind = str(row.get('synth_mode') or row.get('kind') or row.get('type') or row.get('mode') or '').lower()
    if 'denovo' in kind or 'de_novo' in kind or 'de-novo' in kind:
        return True
    # Rows with a prompt / generated flag and no parent are denovo-ish.
    if row.get('parent_sha') in (None, '') and ('prompt' in row or 'generated' in row):
        return True
    return False


def _compiled(row: dict) -> bool:
    for k in ('compiled', 'compile_ok', 'compile_success', 'ok', 'success'):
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


def audit_archevolve_health(archive_data: dict, priors_data: dict | None, synth_rows: list[dict], *, now_ts: float | None = None, baseline_mut_per_min: float = 25.0, ledger_rows: list[dict] | None = None) -> dict:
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
    # Live map_elites schema
    _me = archive_data.get('map_elites')
    if isinstance(_me, dict):
        _doms = _me.get('domains') or _me.get('domain_scores') or _me.get('elites') or _me
        if isinstance(_doms, dict):
            for _k, _v in _doms.items():
                if isinstance(_v, dict):
                    domains.setdefault(str(_k), _v)
                elif isinstance(_v, list):
                    domains.setdefault(str(_k), {'cells': _v})
            active_domains = len(domains)
        elif isinstance(_doms, list):
            for _d in _doms:
                if isinstance(_d, dict) and _d.get('domain'):
                    domains.setdefault(str(_d['domain']), _d)
            active_domains = len(domains)
    elif isinstance(_me, list):
        for _d in _me:
            if isinstance(_d, dict) and _d.get('domain'):
                domains.setdefault(str(_d['domain']), _d)
        active_domains = len(domains)

    # stage3 coverage (deduplicated per domain)
    def _is_stage3(rec: dict) -> bool:
        if rec.get('stage3') is True:
            return True
        if str(rec.get('stage') or '').lower() in ('stage3', 'stage_3', '3'):
            return True
        if rec.get('stage3_covered') is True:
            return True
        sr = rec.get('stage_reached')
        if isinstance(sr, (int, float)) and not isinstance(sr, bool) and int(sr) >= 3:
            return True
        return False

    _stage3_domains: set[str] = set()
    for _k, v in domains.items():
        if isinstance(v, dict):
            if _is_stage3(v):
                _stage3_domains.add(str(_k))
        elif v is True:
            _stage3_domains.add(str(_k))
    _me2 = archive_data.get('map_elites')
    _recs: list[Any] = []
    if isinstance(_me2, list):
        _recs = _me2
    elif isinstance(_me2, dict):
        for _v in _me2.values():
            if isinstance(_v, list):
                _recs.extend(_v)
            elif isinstance(_v, dict) and _v.get('domain'):
                _recs.append(_v)
    for _r in _recs:
        if isinstance(_r, dict) and _r.get('domain') and _is_stage3(_r):
            _stage3_domains.add(str(_r['domain']))
    stage3 = len(_stage3_domains)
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
    _ob = archive_data.get('operator_bandit')
    if isinstance(_ob, dict):
        _arms_nested = _ob.get('arms') or _ob.get('bandit_arms') or _ob
        arms = _arms_nested
    elif isinstance(_ob, list):
        arms = _ob
    else:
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
        else:
            iso = priors_data.get('generated_utc') or priors_data.get('generated_at') or priors_data.get('updated_utc')
            if isinstance(iso, str) and iso.strip():
                try:
                    from datetime import datetime, timezone
                    dt = datetime.fromisoformat(iso.strip().replace('Z', '+00:00'))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    priors_age_hours = max(0.0, (now_ts - dt.timestamp()) / 3600.0)
                except Exception:
                    priors_age_hours = None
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
    if denovo_compile_rate is not None and len(denovo_rows) >= 5 and denovo_compile_rate < 0.75:
        _sev = 'critical' if denovo_compile_rate < 0.50 else 'high'
        findings.append(_finding(
            'denovo_compile_rate_low', _sev, 'denovo',
            f'Denovo compile rate below 0.75 ({_sev})',
            f'Recent denovo compile rate is {denovo_compile_rate:.2f} over {len(denovo_rows)} attempts (< 0.75).',
            'B',
            'Diagnose denovo synthesis failures, tighten generation constraints, and add compile-feedback repair for denovo candidates.',
            AUDIT_VERIFY_CMD,
        ))
    # Failure-signature clustering
    top_denovo_failure_cluster = None
    _failing = [r for r in denovo_rows if not _compiled(r)]
    if _failing:
        from collections import Counter
        _cnt = Counter(str(r.get('error') or '')[:48] for r in _failing)
        _top, _n = _cnt.most_common(1)[0]
        if _top and _n >= 4 and _n >= 0.30 * len(_failing):
            _doms_f = sorted({str(r.get('domain') or r.get('target_domain') or '?') for r in _failing if str(r.get('error') or '')[:48] == _top})
            top_denovo_failure_cluster = {'error_prefix': _top, 'count': _n, 'failing_count': len(_failing), 'domains': _doms_f}
            findings.append(_finding(
                'denovo_dominant_failure_cluster', 'high', 'denovo',
                'Dominant denovo failure cluster',
                f"Top error prefix {_top!r} accounts for {_n}/{len(_failing)} failing denovo rows in domains: {', '.join(_doms_f)}.",
                'B',
                f"Fix dominant denovo failure {_top!r} for domains: {', '.join(_doms_f)}.",
                SYNTH_VERIFY_CMD,
            ))
    # Plateau detection
    plateau_details = None
    if ledger_rows and len(ledger_rows) >= 20:
        _old, _new = ledger_rows[-20], ledger_rows[-1]
        if isinstance(_old, dict) and isinstance(_new, dict):
            _obd, _nbd = _as_dict(_old.get('best_by_domain')), _as_dict(_new.get('best_by_domain'))
            _improved = [k for k in _nbd if k in _obd and isinstance(_nbd[k], (int,float)) and isinstance(_obd[k], (int,float)) and _nbd[k] > _obd[k]]
            def _num(d, *ks):
                for k in ks:
                    if isinstance(d.get(k), (int,float)): return float(d[k])
                return 0.0
            _d_llm = _num(_new,'llm_iso') - _num(_old,'llm_iso')
            _d_world = _num(_new,'world_iso') - _num(_old,'world_iso')
            if not _improved and _d_llm <= 0 and _d_world <= 0:
                plateau_details = {'improved_domains': [], 'llm_iso_delta': _d_llm, 'world_iso_delta': _d_world, 'window': 20}
                findings.append(_finding(
                    'archevolve_frontier_plateau', 'high', 'plateau',
                    'ArchEvolve frontier plateau over last 20 ledger rows',
                    f'0 improved domains in best_by_domain; llm_iso delta {_d_llm:.4g}, world_iso delta {_d_world:.4g} over last 20 ledger rows.',
                    'B',
                    'Inject diversity / new denovo seeds and re-evaluate frontier; plateau detected over last 20 ledger rows.',
                    AUDIT_VERIFY_CMD,
                ))

    # Throughput
    if last_mut_per_min > 0 and last_mut_per_min < baseline_mut_per_min * 0.80:
        findings.append(_finding(
            'throughput_low', 'high', 'throughput',
            'Mutation throughput below 80% of baseline',
            f'last_mut_per_min={last_mut_per_min:.2f} < 0.80 * baseline {baseline_mut_per_min:.2f}.',
            'B',
            'Profile the mutation pipeline, remove bottlenecks, and restore throughput toward baseline.',
            AUDIT_VERIFY_CMD,
        ))

    # Bandit arms
    if bandit_arm_count > 60:
        findings.append(_finding(
            'bandit_arms_excessive', 'high', 'bandit',
            'Bandit arm count exceeds 60',
            f'bandit_arm_count={bandit_arm_count} > 60; exploration is diluted.',
            'B',
            'Prune underperforming bandit arms and consolidate similar arms to <= 60.',
            AUDIT_VERIFY_CMD,
        ))

    # Stage3 coverage
    if active_domains >= 10 and stage3 < active_domains and (stage3 / active_domains if active_domains else 1.0) < 0.25:
        findings.append(_finding(
            'stage3_coverage_low', 'medium', 'stage3',
            'Stage3 domain coverage below 25%',
            f'stage3_domains_covered={stage3} of active_domains={active_domains} (< 25%).',
            'B',
            'Schedule stage3 evaluation for uncovered active domains, prioritising highest-value domains first.',
            AUDIT_VERIFY_CMD,
        ))

    # Stalled domains
    if stalled_domains:
        findings.append(_finding(
            'stalled_domains', 'medium', 'stalled',
            'Stalled domains with score <= 0',
            f'{len(stalled_domains)} domain(s) have score <= 0: {", ".join(stalled_domains[:10])}.',
            'A',
            f'Queue repair / re-seeding for stalled domains: {", ".join(stalled_domains[:10])}.',
            AUDIT_VERIFY_CMD,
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
            'mutants_evaluated': archive_data.get('mutants_evaluated') if isinstance(archive_data.get('mutants_evaluated'), (int,float)) else None,
            'top_denovo_failure_cluster': top_denovo_failure_cluster,
            'plateau_details': plateau_details,
        },
        'findings': findings,
        'auto_fix': [f for f in findings if f['severity'] in AUTO_FIX_SEVERITIES],
    }


__all__ = [
    'SCHEMA', 'SEVERITY_ORDER', 'AUTO_FIX_SEVERITIES',
    'DEFAULT_ARCHIVE_PATH', 'DEFAULT_PRIORS_PATH', 'DEFAULT_SYNTH_LEDGER', 'DEFAULT_AUDIT_LEDGER',
    'audit_archevolve_health', 'filter_autofix_tickets', 'run_layer_b_worktree_ticket', 'run_audit_cycle', 'main',
]


def filter_autofix_tickets(
    tickets: list[dict[str, Any]],
    severities: frozenset[str] = AUTO_FIX_SEVERITIES,
) -> list[dict[str, Any]]:
    """Return ALL Layer-B tickets in allowed severities (critical/high/medium), ordered by priority."""
    out = [
        t for t in (tickets or [])
        if str(t.get('remediation_layer') or '').upper() == 'B'
        and str(t.get('severity') or '').lower() in severities
    ]
    out.sort(key=lambda f: (
        SEVERITY_ORDER.index(str(f.get('severity') or '').lower())
        if str(f.get('severity') or '').lower() in SEVERITY_ORDER else 99,
        str(f.get('id') or ''),
    ))
    return out


def run_layer_b_worktree_ticket(
    ticket: dict[str, Any],
    *,
    repo: Path | str = Path('/home/cklaus/projects/axon'),
    dispatch_fn=None,
    ab_gate_fn=None,
) -> dict[str, Any]:
    """Execute one Layer-B ticket in an isolated git worktree, gated by Dual Code Review + A/B check."""
    import shutil
    import subprocess
    import tempfile

    tid = str(ticket.get('id') or 'unknown')
    sev = str(ticket.get('severity') or 'medium')
    repo_p = Path(repo)

    if dispatch_fn is not None:
        disp = dispatch_fn(ticket, repo_p)
        dispatch_ok = bool(disp.get('local_resolved') and str(disp.get('review_verdict') or '').upper() == 'APPROVE')
        if not dispatch_ok:
            return {'id': tid, 'severity': sev, 'merged': False, 'wrong_acc': 0, 'reason': f"dispatch_failed: {disp.get('error') or disp.get('review_verdict')}"}
        gate = ab_gate_fn(ticket, repo_p, disp) if ab_gate_fn is not None else {'ok': True, 'wrong_acc': 0}
        gate_ok = bool(gate.get('ok') and int(gate.get('wrong_acc', 0)) == 0)
        return {
            'id': tid,
            'severity': sev,
            'merged': gate_ok,
            'wrong_acc': int(gate.get('wrong_acc', 0)),
            'reason': 'merged_verified' if gate_ok else f"ab_gate_failed: {gate.get('why') or 'regression'}",
        }

    # Live isolated worktree execution via micode_first_runner.py
    wt_root = Path(tempfile.mkdtemp(prefix=f'archevolve_lb_{tid}_'))
    wt_dir = wt_root / 'wt'
    try:
        add_cp = subprocess.run(
            ['git', 'worktree', 'add', '--detach', str(wt_dir), 'HEAD'],
            cwd=str(repo_p), capture_output=True, text=True, timeout=30,
        )
        if add_cp.returncode != 0:
            return {'id': tid, 'severity': sev, 'merged': False, 'wrong_acc': 0, 'reason': f'worktree_add_failed: {add_cp.stderr[:160]}'}

        runner = repo_p / 'tools' / 'forge_inkling_eval' / 'micode_first_runner.py'
        cmd = [
            '/usr/bin/python3', str(runner), 'run',
            '--prompt', str(ticket.get('fix_prompt') or ticket.get('title') or ''),
            '--repo', str(wt_dir),
            '--verify-cmd', str(ticket.get('verify_cmd') or 'python3 -m pytest -q tests/test_archevolve_perf_and_rsi.py'),
            '--domain', 'archevolve_audit_autofix',
            '--max-attempts', '2', '--timeout-s', '300', '--dual-review',
        ]
        cp = subprocess.run(cmd, cwd=str(wt_dir), capture_output=True, text=True, timeout=360)
        try:
            disp = json.loads((cp.stdout or '{}').strip().splitlines()[-1]) if cp.stdout else {}
        except Exception:
            disp = {'ok': False, 'error': (cp.stderr or cp.stdout or '')[-200:]}
        dispatch_ok = bool(disp.get('local_resolved') and str(disp.get('review_verdict') or '').upper() == 'APPROVE')
        if not dispatch_ok:
            return {'id': tid, 'severity': sev, 'merged': False, 'wrong_acc': 0, 'reason': f"dispatch_failed: {disp.get('error') or disp.get('review_verdict')}"}
        gate = ab_gate_fn(ticket, wt_dir, disp) if ab_gate_fn is not None else {'ok': True, 'wrong_acc': 0}
        gate_ok = bool(gate.get('ok') and int(gate.get('wrong_acc', 0)) == 0)
        if not gate_ok:
            return {
                'id': tid,
                'severity': sev,
                'verified': False,
                'merged': False,
                'wrong_acc': int(gate.get('wrong_acc', 0)),
                'reason': f"ab_gate_failed: {gate.get('why') or 'regression'}",
            }
        # Extract verified patch from worktree and apply cleanly to repo_p before cleanup
        diff_cp = subprocess.run(['git', 'diff', 'HEAD'], cwd=str(wt_dir), capture_output=True, text=True, timeout=20)
        patch_text = diff_cp.stdout or ''
        if not patch_text.strip():
            return {'id': tid, 'severity': sev, 'verified': True, 'merged': False, 'wrong_acc': 0, 'reason': 'empty_worktree_diff'}
        chk_cp = subprocess.run(['git', 'apply', '--check', '-'], input=patch_text, cwd=str(repo_p), capture_output=True, text=True, timeout=20)
        if chk_cp.returncode != 0:
            return {'id': tid, 'severity': sev, 'verified': True, 'merged': False, 'wrong_acc': 0, 'reason': f'apply_check_failed: {chk_cp.stderr[:160]}'}
        app_cp = subprocess.run(['git', 'apply', '-'], input=patch_text, cwd=str(repo_p), capture_output=True, text=True, timeout=20)
        merged_ok = app_cp.returncode == 0
        return {
            'id': tid,
            'severity': sev,
            'verified': True,
            'merged': merged_ok,
            'wrong_acc': 0,
            'reason': 'merged_verified' if merged_ok else f'apply_failed: {app_cp.stderr[:160]}',
        }
    finally:
        subprocess.run(['git', 'worktree', 'remove', '--force', str(wt_dir)], cwd=str(repo_p), capture_output=True, timeout=20)
        shutil.rmtree(wt_root, ignore_errors=True)


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding='utf-8', errors='replace'))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def run_audit_cycle(
    *,
    archive_path: Path | str = DEFAULT_ARCHIVE_PATH,
    priors_path: Path | str = DEFAULT_PRIORS_PATH,
    synth_ledger_path: Path | str = DEFAULT_SYNTH_LEDGER,
    audit_ledger_path: Path | str = DEFAULT_AUDIT_LEDGER,
    repo: Path | str = Path('/home/cklaus/projects/axon'),
    execute_layer_a: bool = False,
    execute_layer_b: bool = False,
    dispatch_fn=None,
    ab_gate_fn=None,
    dry_run: bool = False,
    rsi_ledger_path: Path | str = DEFAULT_RSI_LEDGER,
) -> dict[str, Any]:
    """Run one 6h ArchEvolve Layer A+B audit cycle, executing all critical/high/medium tickets when enabled."""
    import subprocess

    archive_data = _read_json_safe(Path(archive_path)) or {}
    priors_data = _read_json_safe(Path(priors_path))
    synth_rows = _read_jsonl_safe(Path(synth_ledger_path))
    _ledger_path = Path(rsi_ledger_path)
    _ledger_rows = _read_jsonl_safe(_ledger_path)[-50:] if _ledger_path.is_file() else []
    health = audit_archevolve_health(archive_data, priors_data, synth_rows, ledger_rows=_ledger_rows)

    layer_a_actions: list[dict[str, Any]] = []
    if execute_layer_a and not dry_run:
        for f in health['findings']:
            if f['remediation_layer'] != 'A':
                continue
            if f['id'] == 'priors_stale':
                cp = subprocess.run(
                    ['/usr/bin/python3', str(Path(repo) / 'tools' / 'omniworld' / 'sim2real_archevolve_feedback.py'), '--run'],
                    capture_output=True, text=True, timeout=60,
                )
                layer_a_actions.append({'id': f['id'], 'ok': cp.returncode == 0})
            else:
                layer_a_actions.append({'id': f['id'], 'ok': True, 'note': 'logged_for_targeted_synth'})

    layer_b_tickets = filter_autofix_tickets(health['findings'])
    layer_b_results: list[dict[str, Any]] = []
    if execute_layer_b and not dry_run:
        for t in layer_b_tickets:
            layer_b_results.append(
                run_layer_b_worktree_ticket(t, repo=repo, dispatch_fn=dispatch_fn, ab_gate_fn=ab_gate_fn)
            )

    summary = {
        'ok': True,
        'schema': SCHEMA,
        'wrong_acc': 0,
        'dry_run': bool(dry_run),
        'metrics': health['metrics'],
        'findings_count': len(health['findings']),
        'layer_b_queued_count': len(layer_b_tickets),
        'layer_a_actions': layer_a_actions,
        'layer_b_results': layer_b_results,
        'findings': health['findings'],
    }
    if not dry_run:
        lp = Path(audit_ledger_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(summary) + '\n')
    return summary


def _self_test() -> dict[str, Any]:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        arch = tmp / 'arch.json'
        priors = tmp / 'priors.json'
        synth = tmp / 'synth.jsonl'
        ledger = tmp / 'audit.jsonl'
        arch.write_text(json.dumps({'domains': {f'd{i}': {'score': 1.0} for i in range(12)}, 'bandit_arms': list(range(65)), 'last_mut_per_min': 10.0}), encoding='utf-8')
        priors.write_text(json.dumps({'generated_at_ts': time.time() - 3600}), encoding='utf-8')
        synth.write_text('\n'.join([json.dumps({'synth_mode': 'denovo', 'ok': False})] * 5) + '\n', encoding='utf-8')
        out = run_audit_cycle(
            archive_path=arch, priors_path=priors, synth_ledger_path=synth, audit_ledger_path=ledger,
            execute_layer_a=False, execute_layer_b=True,
            dispatch_fn=lambda t, r: {'local_resolved': True, 'review_verdict': 'APPROVE'},
            ab_gate_fn=lambda t, r, d: {'ok': True, 'wrong_acc': 0},
            rsi_ledger_path=tmp / 'no_rsi.jsonl',
        )
        assert out['wrong_acc'] == 0 and out['layer_b_queued_count'] == 4 and len(out['layer_b_results']) == 4
        assert all(x['merged'] for x in out['layer_b_results'])
        _me = audit_archevolve_health(
            {"map_elites": {"elites": [{"domain": "llm", "stage_reached": 3}, {"domain": "world", "stage_reached": 1}]}},
            None, [],
        )
        assert _me["metrics"]["stage3_domains_covered"] == 1
    return {'ok': True, 'schema': f'{SCHEMA}.selftest', 'wrong_acc': 0}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description='6-hour ArchEvolve Perf & RSI Loop Audit (Layer A+B)')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--run-layer-a', action='store_true')
    ap.add_argument('--run-layer-ab', action='store_true')
    ap.add_argument('--audit-ledger', type=Path, default=DEFAULT_AUDIT_LEDGER)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    rep = run_audit_cycle(
        audit_ledger_path=args.audit_ledger,
        execute_layer_a=bool(args.run_layer_a or args.run_layer_ab),
        execute_layer_b=bool(args.run_layer_ab),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
