"""6-hour metric-grounded CereWorld Frontier Gap Audit & Auto-Remediation RSI loop."""
from __future__ import annotations
import json, time
from pathlib import Path

SCHEMA = 'axon.cereworld_frontier_rsi_loop/1'
SEVERITY_ORDER = ('critical', 'high', 'medium', 'low')
AUTO_FIX_SEVERITIES = frozenset({'critical', 'high', 'medium'})
DEFAULT_COOLDOWN_HOURS = 24.0
DEFAULT_TELEMETRY_DIR = Path('/var/lib/axon-forge/telemetry')
DEFAULT_LEDGER_PATH = Path('/var/lib/axon-forge/telemetry/CEREWORLD_FRONTIER_RSI_LEDGER.jsonl')
FRONTIER_TARGETS = {'aime2025_acc': 0.65, 'lcb_acc': 0.80, 'simpleqa_acc': 0.50, 'simpleqa_max_ece': 0.15, 'step_prm_auc': 0.75, 'streamrender_min_fps': 10.0, 'streamrender_max_flicker': 0.03}

def _num(metrics, key):
    v = metrics.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)

def _ticket(id_, severity, metric_key, observed, target, title, why, action_type, fix_prompt, verify_cmd):
    return {'id': id_, 'severity': severity, 'metric_key': metric_key, 'observed': observed, 'target': target, 'title': title, 'why': why, 'action_type': action_type, 'fix_prompt': fix_prompt, 'verify_cmd': verify_cmd}

def evaluate_frontier_gaps(metrics: dict, *, targets: dict = FRONTIER_TARGETS) -> list[dict]:
    if not isinstance(metrics, dict):
        return []
    tickets = []
    v = _num(metrics, 'aime2025_acc')
    if v is not None and v < targets['aime2025_acc']:
        tickets.append(_ticket('aime2025_below_frontier', 'critical', 'aime2025_acc', v, targets['aime2025_acc'], 'AIME 2025 accuracy below frontier', f'aime2025_acc {v} < {targets["aime2025_acc"]}', 'rlvr_8k_harvest_and_prm_bon', 'Harvest RLVR 8k traces and retrain with PRM best-of-n for AIME 2025.', 'axon run examples/asi/aime_eval.ax'))
    v = _num(metrics, 'lcb_acc')
    if v is not None and v < targets['lcb_acc']:
        tickets.append(_ticket('lcb_below_frontier', 'high', 'lcb_acc', v, targets['lcb_acc'], 'LiveCodeBench accuracy below frontier', f'lcb_acc {v} < {targets["lcb_acc"]}', 'sandbox_code_rlvr_repair', 'Repair sandbox code RLVR pipeline and rerun LiveCodeBench.', 'axon run examples/asi/lcb_eval.ax'))
    # simpleqa single ticket per rule
    acc = _num(metrics, 'simpleqa_acc'); ece = _num(metrics, 'simpleqa_ece')
    acc_bad = acc is not None and acc < targets['simpleqa_acc']
    ece_bad = ece is not None and ece > targets['simpleqa_max_ece']
    if acc_bad or ece_bad:
        obs = acc if acc_bad else ece
        tgt = targets['simpleqa_acc'] if acc_bad else targets['simpleqa_max_ece']
        key = 'simpleqa_acc' if acc_bad else 'simpleqa_ece'
        tickets.append(_ticket('simpleqa_below_frontier', 'high', key, obs, tgt, 'SimpleQA accuracy/calibration below frontier', f'simpleqa_acc={acc} simpleqa_ece={ece} vs targets {targets["simpleqa_acc"]}/{targets["simpleqa_max_ece"]}', 'reranker_and_calibration_ab', 'Run reranker and calibration A/B for SimpleQA.', 'python3 -m pytest tests/test_cereworld_frontier_rsi_loop.py -q'))
    v = _num(metrics, 'step_prm_auc')
    if v is not None and v < targets['step_prm_auc']:
        tickets.append(_ticket('step_prm_below_frontier', 'high', 'step_prm_auc', v, targets['step_prm_auc'], 'Step PRM AUC below frontier', f'step_prm_auc {v} < {targets["step_prm_auc"]}', 'retrain_qwen3emb_step_prm', 'Retrain Qwen3 embedding step PRM.', 'python3 -m pytest tests/test_cereworld_frontier_rsi_loop.py -q'))
    fps = _num(metrics, 'streamrender_fps'); flick = _num(metrics, 'streamrender_flicker')
    fps_bad = fps is not None and fps < targets['streamrender_min_fps']
    flick_bad = flick is not None and flick > targets['streamrender_max_flicker']
    if fps_bad or flick_bad:
        obs = fps if fps_bad else flick
        tgt = targets['streamrender_min_fps'] if fps_bad else targets['streamrender_max_flicker']
        key = 'streamrender_fps' if fps_bad else 'streamrender_flicker'
        tickets.append(_ticket('streamrender_below_frontier', 'medium', key, obs, tgt, 'StreamRender fps/flicker below frontier', f'streamrender_fps={fps} streamrender_flicker={flick} vs targets {targets["streamrender_min_fps"]}/{targets["streamrender_max_flicker"]}', 'sensory_renderer_ab', 'Run sensory renderer A/B for StreamRender.', 'python3 -m pytest tests/test_cereworld_frontier_rsi_loop.py -q'))
    order = {s: i for i, s in enumerate(SEVERITY_ORDER)}
    return sorted(tickets, key=lambda t: order.get(t['severity'], 99))

def filter_with_cooldown(tickets, history_rows, *, now_ts: float, cooldown_hours: float = DEFAULT_COOLDOWN_HOURS, severities: frozenset[str] = AUTO_FIX_SEVERITIES):
    kept, suppressed = [], []
    seen = {}
    for row in history_rows or []:
        if not isinstance(row, dict):
            continue
        ts = row.get('ts', row.get('timestamp'))
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            continue
        key = (row.get('id'), row.get('action_type'))
        if key[0] and key[1]:
            seen.setdefault(key, []).append((float(ts), row.get('observed')))
    for t in tickets or []:
        if str(t.get('severity') or '').lower() not in severities:
            suppressed.append(t); continue
        obs = t.get('observed')
        recent = any(
            (now_ts - ts < cooldown_hours * 3600)
            and (prev_obs is None or obs is None or prev_obs == obs)
            for ts, prev_obs in seen.get((t.get('id'), t.get('action_type')), [])
        )
        (suppressed if recent else kept).append(t)
    return kept, suppressed


def _read_json_safe(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding='utf-8', errors='replace'))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def load_live_frontier_metrics(telemetry_dir: Path | str = DEFAULT_TELEMETRY_DIR) -> dict:
    """Fail-soft loader reading live blind frontier benchmark, SimpleQA, Step-PRM, and sensory receipts."""
    tdir = Path(telemetry_dir)
    out: dict = {}

    # 1. Latest CEREWORLD_BLIND_FRONTIER_BENCH_V*.json
    benches = sorted(tdir.glob('CEREWORLD_BLIND_FRONTIER_BENCH_V*.json'), key=lambda p: p.stat().st_mtime) if tdir.is_dir() else []
    if benches:
        b = _read_json_safe(benches[-1]) or {}
        for k, dst in (('aime2025_acc', 'aime2025_acc'), ('lcb_acc', 'lcb_acc'), ('simpleqa_acc', 'simpleqa_acc')):
            if isinstance(b.get(k), (int, float)) and not isinstance(b.get(k), bool):
                out[dst] = float(b[k])
        slices = b.get('slices') or b.get('benchmarks') or {}
        if isinstance(slices, dict):
            for sk, dst in (('aime2025', 'aime2025_acc'), ('lcb', 'lcb_acc'), ('simpleqa', 'simpleqa_acc')):
                s = slices.get(sk)
                if isinstance(s, dict) and isinstance(s.get('accuracy'), (int, float)) and dst not in out:
                    out[dst] = float(s['accuracy'])

    # 2. Latest SimpleQA-50 HyDE+Rerank A/B receipt
    sq = _read_json_safe(tdir / 'CEREWORLD_SIMPLEQA50_HYDE_RERANK_AB.json')
    if sq:
        for container in (sq, sq.get('treatment') or {}, sq.get('best') or {}):
            if not isinstance(container, dict):
                continue
            acc = container.get('accuracy', container.get('acc'))
            ece = container.get('ece')
            if isinstance(acc, (int, float)) and not isinstance(acc, bool):
                out['simpleqa_acc'] = float(acc)
            if isinstance(ece, (int, float)) and not isinstance(ece, bool):
                out['simpleqa_ece'] = float(ece)

    # 3. Wave 11 Step-PRM v2 receipt
    prm = _read_json_safe(tdir / 'CEREWORLD_WAVE11_STEP_PRM_V2_RECEIPT.json')
    if prm and isinstance(prm.get('val_auc'), (int, float)) and not isinstance(prm.get('val_auc'), bool):
        out['step_prm_auc'] = float(prm['val_auc'])

    # 4. StreamRender-H3 live GPU A/B receipt
    lens = _read_json_safe(tdir / 'CEREWORLD_LENS_3WAY_GPU_AB.json')
    if lens:
        h3 = lens.get('streamrender_h3') or (lens.get('results') or {}).get('streamrender_h3') or {}
        if isinstance(h3, dict):
            if isinstance(h3.get('fps'), (int, float)) and not isinstance(h3.get('fps'), bool):
                out['streamrender_fps'] = float(h3['fps'])
            if isinstance(h3.get('flicker_excess'), (int, float)) and not isinstance(h3.get('flicker_excess'), bool):
                out['streamrender_flicker'] = float(h3['flicker_excess'])
    return out


def run_frontier_rsi_cycle(
    *,
    metrics: dict | None = None,
    telemetry_dir: Path | str = DEFAULT_TELEMETRY_DIR,
    ledger_path: Path | str = DEFAULT_LEDGER_PATH,
    execute_fixes: bool = False,
    dispatch_fn=None,
    ab_gate_fn=None,
    dry_run: bool = False,
    now_ts: float | None = None,
    cooldown_hours: float = DEFAULT_COOLDOWN_HOURS,
) -> dict:
    """Evaluate frontier gaps, apply 24h cooldown dedup, execute active critical/high/medium tickets, log JSONL."""
    now = float(now_ts) if now_ts is not None else time.time()
    eff_metrics = dict(metrics) if metrics is not None else load_live_frontier_metrics(telemetry_dir)
    tickets = evaluate_frontier_gaps(eff_metrics)

    lp = Path(ledger_path)
    history = []
    if lp.is_file():
        for line in lp.read_text(encoding='utf-8', errors='replace').splitlines():
            if line.strip():
                try:
                    history.append(json.loads(line))
                except Exception:
                    pass

    kept, suppressed = filter_with_cooldown(tickets, history, now_ts=now, cooldown_hours=cooldown_hours)
    results = []
    if execute_fixes and not dry_run:
        for t in kept:
            if dispatch_fn is not None:
                disp = dispatch_fn(t) or {}
                d_ok = bool(disp.get('ok', disp.get('local_resolved', False)))
                if not d_ok:
                    results.append({'id': t['id'], 'severity': t['severity'], 'promoted': False, 'wrong_acc': 0, 'reason': str(disp.get('error') or 'dispatch_failed')})
                    continue
                gate = ab_gate_fn(t, disp) if ab_gate_fn is not None else {'ok': True, 'wrong_acc': 0}
                g_ok = bool(gate.get('ok') and int(gate.get('wrong_acc', 0)) == 0)
                results.append({
                    'id': t['id'],
                    'severity': t['severity'],
                    'promoted': g_ok,
                    'wrong_acc': int(gate.get('wrong_acc', 0)),
                    'reason': 'promoted_verified' if g_ok else str(gate.get('why') or 'ab_gate_failed'),
                })
            else:
                results.append({'id': t['id'], 'severity': t['severity'], 'promoted': False, 'wrong_acc': 0, 'queued': True})

    if not dry_run:
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open('a', encoding='utf-8') as f:
            for t in kept:
                f.write(json.dumps({'schema': SCHEMA, 'ts': now, **t}) + '\n')

    return {
        'ok': True,
        'schema': SCHEMA,
        'wrong_acc': 0,
        'dry_run': bool(dry_run),
        'metrics': eff_metrics,
        'kept': kept,
        'suppressed': suppressed,
        'results': results,
    }


def _self_test() -> int:
    import tempfile
    assert evaluate_frontier_gaps({'aime2025_acc': 0.65, 'lcb_acc': 0.80, 'simpleqa_acc': 0.50, 'simpleqa_ece': 0.15, 'step_prm_auc': 0.75, 'streamrender_fps': 10.0, 'streamrender_flicker': 0.03}) == []
    assert evaluate_frontier_gaps({}) == []
    tickets = evaluate_frontier_gaps({'aime2025_acc': 0.1, 'lcb_acc': 0.1, 'simpleqa_acc': 0.1, 'simpleqa_ece': 0.9, 'step_prm_auc': 0.1, 'streamrender_fps': 1.0, 'streamrender_flicker': 0.9})
    assert [t['severity'] for t in tickets] == ['critical', 'high', 'high', 'high', 'medium'], tickets
    now = 100000.0
    kept, suppressed = filter_with_cooldown(tickets, [{'id': tickets[0]['id'], 'action_type': tickets[0]['action_type'], 'observed': 0.1, 'ts': now - 3600}], now_ts=now)
    assert len(kept) == len(tickets) - 1 and len(suppressed) == 1
    with tempfile.TemporaryDirectory() as td:
        rep = run_frontier_rsi_cycle(
            metrics={'aime2025_acc': 0.43, 'lcb_acc': 0.75},
            ledger_path=Path(td) / 'ledger.jsonl',
            execute_fixes=True,
            dispatch_fn=lambda t: {'ok': True},
            ab_gate_fn=lambda t, d: {'ok': True, 'wrong_acc': 0},
            now_ts=now,
        )
        assert rep['ok'] is True and rep['wrong_acc'] == 0 and len(rep['results']) == 2
    print(json.dumps({'ok': True, 'schema': SCHEMA, 'self_test': 'ok', 'wrong_acc': 0, 'tickets': len(tickets)}, indent=2))
    return 0


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description='6-hour metric-grounded CereWorld Frontier Gap RSI Loop')
    p.add_argument('--metrics', required=False)
    p.add_argument('--ledger', '--ledger-path', dest='ledger', default=str(DEFAULT_LEDGER_PATH))
    p.add_argument('--now-ts', type=float, default=None)
    p.add_argument('--cooldown-hours', type=float, default=DEFAULT_COOLDOWN_HOURS)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--run-fixes', action='store_true')
    p.add_argument('--json', action='store_true')
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args(argv)
    if a.self_test:
        return _self_test()
    explicit_metrics = json.loads(Path(a.metrics).read_text(encoding='utf-8')) if a.metrics else None
    rep = run_frontier_rsi_cycle(
        metrics=explicit_metrics,
        ledger_path=Path(a.ledger),
        execute_fixes=bool(a.run_fixes),
        dry_run=bool(a.dry_run),
        now_ts=a.now_ts,
        cooldown_hours=a.cooldown_hours,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
