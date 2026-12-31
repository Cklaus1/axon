"""Hermetic unit tests for tools/forge_inkling_eval/archevolve_perf_rsi_audit.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.forge_inkling_eval.archevolve_perf_rsi_audit import (
    SCHEMA, SEVERITY_ORDER, AUTO_FIX_SEVERITIES,
    DEFAULT_ARCHIVE_PATH, DEFAULT_PRIORS_PATH, DEFAULT_SYNTH_LEDGER, DEFAULT_AUDIT_LEDGER,
    audit_archevolve_health,
)

NOW = 1_700_000_000.0
FRESH = {'generated_at_ts': NOW - 3600.0}  # 1h old


def _ids(r):
    return [f['id'] for f in r['findings']]


def test_constants():
    assert SCHEMA == 'axon.archevolve_perf_rsi_audit/1'
    assert SEVERITY_ORDER == ('critical', 'high', 'medium', 'low')
    assert AUTO_FIX_SEVERITIES == frozenset({'critical', 'high', 'medium'})
    assert DEFAULT_ARCHIVE_PATH.name == 'ARCHEVOLVE_MAP_ELITES.json'
    assert DEFAULT_PRIORS_PATH.name == 'ARCHEVOLVE_SIM2REAL_PRIORS.json'
    assert DEFAULT_SYNTH_LEDGER.name == 'archevolve_llm_synth_ledger.jsonl'
    assert DEFAULT_AUDIT_LEDGER.name == 'ARCHEVOLVE_RSI_AUDIT_LEDGER.jsonl'


def test_empty_inputs_only_priors_finding():
    r = audit_archevolve_health({}, None, [], now_ts=NOW)
    assert r['schema'] == SCHEMA
    assert r['metrics']['active_domains'] == 0
    assert r['metrics']['denovo_compile_rate'] is None
    assert _ids(r) == ['priors_stale']
    assert r['findings'][0]['severity'] == 'high'
    assert r['findings'][0]['remediation_layer'] == 'A'


def test_healthy_no_findings():
    archive = {'domains': {f'd{i}': {'score': 1.0, 'stage3': True} for i in range(12)},
               'bandit_arms': [1] * 10, 'evaluated_shas': ['a', 'b'], 'last_mut_per_min': 25.0}
    rows = [{'denovo': True, 'compiled': True}, {'denovo': True, 'compiled': True}]
    r = audit_archevolve_health(archive, FRESH, rows, now_ts=NOW)
    assert r['findings'] == []
    assert r['metrics']['denovo_compile_rate'] == 1.0
    assert r['metrics']['priors_age_hours'] == 1.0


def test_stale_priors():
    r = audit_archevolve_health({}, {'generated_at_ts': NOW - 13 * 3600}, [], now_ts=NOW)
    assert 'priors_stale' in _ids(r)


def test_denovo_low_rate_critical_and_needs_two_rows():
    rows = [{'denovo': True, 'compiled': False}] * 5
    r = audit_archevolve_health({}, FRESH, rows, now_ts=NOW)
    f = next(x for x in r['findings'] if x['id'] == 'denovo_compile_rate_low')
    assert f['severity'] == 'critical' and f['remediation_layer'] == 'B'
    # <5 rows: no finding
    r1 = audit_archevolve_health({}, FRESH, rows[:4], now_ts=NOW)
    assert 'denovo_compile_rate_low' not in _ids(r1)


def test_throughput_only_when_positive_and_below_80pct():
    assert 'throughput_low' in _ids(audit_archevolve_health({'last_mut_per_min': 19.0}, FRESH, [], now_ts=NOW))
    assert 'throughput_low' not in _ids(audit_archevolve_health({'last_mut_per_min': 0.0}, FRESH, [], now_ts=NOW))
    assert 'throughput_low' not in _ids(audit_archevolve_health({'last_mut_per_min': 20.0}, FRESH, [], now_ts=NOW))


def test_bandit_and_stage3_and_stalled():
    archive = {'domains': {f'd{i}': {'score': 1.0} for i in range(12)} | {'bad': {'score': 0.0}},
               'bandit_arms': list(range(61))}
    r = audit_archevolve_health(archive, FRESH, [], now_ts=NOW)
    assert 'bandit_arms_excessive' in _ids(r)
    assert 'stage3_coverage_low' in _ids(r)
    assert 'stalled_domains' in _ids(r)
    assert r['metrics']['stalled_domains'] == ['bad']
    # finding shape
    for f in r['findings']:
        assert set(f) >= {'id', 'severity', 'category', 'title', 'why', 'remediation_layer', 'fix_prompt', 'verify_cmd'}
        assert f['remediation_layer'] in ('A', 'B')


def test_deterministic_ordering():
    archive = {'domains': {f'd{i}': {'score': 0.0} for i in range(12)}, 'bandit_arms': list(range(61)), 'last_mut_per_min': 1.0}
    rows = [{'denovo': True, 'compiled': False}] * 5
    r1 = audit_archevolve_health(archive, None, rows, now_ts=NOW)
    r2 = audit_archevolve_health(archive, None, rows, now_ts=NOW)
    assert r1 == r2
    sev = [SEVERITY_ORDER.index(f['severity']) for f in r1['findings']]
    assert sev == sorted(sev)
    assert r1['auto_fix'] == [f for f in r1['findings'] if f['severity'] in AUTO_FIX_SEVERITIES]


def test_filter_autofix_tickets_and_layer_b_worktree_gate(tmp_path: Path):
    import json
    from tools.forge_inkling_eval.archevolve_perf_rsi_audit import (
        filter_autofix_tickets,
        run_layer_b_worktree_ticket,
        run_audit_cycle,
    )
    tickets = [
        {'id': 'low_1', 'severity': 'low', 'remediation_layer': 'B'},
        {'id': 'med_1', 'severity': 'medium', 'remediation_layer': 'B'},
        {'id': 'crit_1', 'severity': 'critical', 'remediation_layer': 'B'},
        {'id': 'high_a', 'severity': 'high', 'remediation_layer': 'A'},
        {'id': 'high_b', 'severity': 'high', 'remediation_layer': 'B'},
    ]
    selected = filter_autofix_tickets(tickets)
    assert [t['id'] for t in selected] == ['crit_1', 'high_b', 'med_1']

    ok_res = run_layer_b_worktree_ticket(
        selected[0],
        repo=tmp_path,
        dispatch_fn=lambda t, r: {'local_resolved': True, 'review_verdict': 'APPROVE'},
        ab_gate_fn=lambda t, r, d: {'ok': True, 'wrong_acc': 0},
    )
    assert ok_res['merged'] is True and ok_res['wrong_acc'] == 0

    fail_res = run_layer_b_worktree_ticket(
        selected[0],
        repo=tmp_path,
        dispatch_fn=lambda t, r: {'local_resolved': True, 'review_verdict': 'APPROVE'},
        ab_gate_fn=lambda t, r, d: {'ok': False, 'wrong_acc': 0, 'why': 'perf_regressed_12pct'},
    )
    assert fail_res['merged'] is False and 'perf_regressed_12pct' in fail_res['reason']

    arch = tmp_path / 'arch.json'
    priors = tmp_path / 'priors.json'
    synth = tmp_path / 'synth.jsonl'
    ledger = tmp_path / 'audit.jsonl'
    arch.write_text(json.dumps({'domains': {f'd{i}': {'score': 1.0} for i in range(12)}, 'bandit_arms': list(range(62))}), encoding='utf-8')
    priors.write_text(json.dumps({'generated_at_ts': NOW}), encoding='utf-8')
    synth.write_text('\n'.join(json.dumps({'synth_mode': 'denovo', 'ok': False}) for _ in range(5)) + '\n', encoding='utf-8')
    out = run_audit_cycle(
        archive_path=arch, priors_path=priors, synth_ledger_path=synth, audit_ledger_path=ledger,
        repo=tmp_path, execute_layer_a=False, execute_layer_b=True,
        dispatch_fn=lambda t, r: {'local_resolved': True, 'review_verdict': 'APPROVE'},
        ab_gate_fn=lambda t, r, d: {'ok': True, 'wrong_acc': 0},
    )
    assert out['wrong_acc'] == 0 and out['layer_b_queued_count'] >= 3
    lines = [json.loads(ln) for ln in ledger.read_text(encoding='utf-8').splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0]['wrong_acc'] == 0


def test_live_map_elites_and_bandit_and_mutants():
    r = audit_archevolve_health(
        {"map_elites": [{"domain": "d1", "stage3": True}, {"domain": "d2"}],
         "operator_bandit": {"arms": {"a": 1, "b": 2, "c": 3}}, "mutants_evaluated": 42},
        None, [])
    assert r["metrics"]["active_domains"] == 2
    assert r["metrics"]["stage3_domains_covered"] == 1
    assert r["metrics"]["bandit_arm_count"] == 3
    assert r["metrics"]["mutants_evaluated"] == 42

def test_denovo_high_band_and_cluster():
    rows = [{"synth_mode": "denovo", "ok": False, "error": "compile boom: x", "domain": "d1"}] * 4 + [{"synth_mode": "denovo", "ok": True}] * 4
    r = audit_archevolve_health({}, None, rows)
    by = {f["id"]: f for f in r["findings"]}
    assert by["denovo_compile_rate_low"]["severity"] == "high"
    assert by["denovo_dominant_failure_cluster"]["severity"] == "high"
    assert r["metrics"]["top_denovo_failure_cluster"]["count"] == 4 and r["metrics"]["denovo_compile_rate"] == 0.5
    assert "archevolve_llm_topology_synth.py --self-test" in by["denovo_dominant_failure_cluster"]["verify_cmd"]

def test_plateau():
    ledger = [{"best_by_domain": {"d1": 1.0}, "llm_iso": 1.0, "world_iso": 1.0} for _ in range(20)]
    r = audit_archevolve_health({}, None, [], ledger_rows=ledger)
    assert any(f["id"] == "archevolve_frontier_plateau" and f["severity"] == "high" for f in r["findings"])
    assert r["metrics"]["plateau_details"] is not None
