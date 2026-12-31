import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'forge_inkling_eval'))
import cereworld_frontier_rsi_loop as m

def test_constants():
    assert m.SCHEMA == 'axon.cereworld_frontier_rsi_loop/1'
    assert m.SEVERITY_ORDER == ('critical','high','medium','low')
    assert m.AUTO_FIX_SEVERITIES == frozenset({'critical','high','medium'})
    assert m.DEFAULT_COOLDOWN_HOURS == 24.0
    assert m.FRONTIER_TARGETS['aime2025_acc'] == 0.65

def test_all_below_sorted_and_single_simpleqa_streamrender():
    t = m.evaluate_frontier_gaps({'aime2025_acc':0.1,'lcb_acc':0.1,'simpleqa_acc':0.1,'simpleqa_ece':0.9,'step_prm_auc':0.1,'streamrender_fps':1.0,'streamrender_flicker':0.9})
    assert [x['severity'] for x in t] == ['critical','high','high','high','medium']
    assert len([x for x in t if x['action_type']=='reranker_and_calibration_ab']) == 1
    assert len([x for x in t if x['action_type']=='sensory_renderer_ab']) == 1
    assert t[0]['action_type'] == 'rlvr_8k_harvest_and_prm_bon'
    assert all(set(x) >= {'id','severity','metric_key','observed','target','title','why','action_type','fix_prompt','verify_cmd'} for x in t)

def test_boundary_and_missing_nonnumeric_pass():
    assert m.evaluate_frontier_gaps({'aime2025_acc':0.65,'lcb_acc':0.80,'simpleqa_acc':0.50,'simpleqa_ece':0.15,'step_prm_auc':0.75,'streamrender_fps':10.0,'streamrender_flicker':0.03}) == []
    assert m.evaluate_frontier_gaps({}) == []
    assert m.evaluate_frontier_gaps({'aime2025_acc':'bad','lcb_acc':None,'simpleqa_acc':True}) == []

def test_cooldown(tmp_path, monkeypatch):
    tickets = m.evaluate_frontier_gaps({'aime2025_acc':0.1})
    now = 100000.0
    kept, supp = m.filter_with_cooldown(tickets, [{'id':tickets[0]['id'],'action_type':tickets[0]['action_type'],'ts':now-3600}], now_ts=now)
    assert kept == [] and len(supp) == 1
    kept, supp = m.filter_with_cooldown(tickets, [{'id':tickets[0]['id'],'action_type':tickets[0]['action_type'],'ts':now-25*3600}], now_ts=now)
    assert len(kept) == 1
    # low never auto-fixable
    low = dict(tickets[0], severity='low')
    kept, supp = m.filter_with_cooldown([low], [], now_ts=now)
    assert kept == [] and supp == [low]
    # metric change within 24h re-triggers immediately
    kept_chg, supp_chg = m.filter_with_cooldown(
        tickets,
        [{'id': tickets[0]['id'], 'action_type': tickets[0]['action_type'], 'observed': 0.2, 'ts': now - 600}],
        now_ts=now,
    )
    assert len(kept_chg) == 1 and supp_chg == []


def test_run_frontier_rsi_cycle_ab_gate_and_live_loader(tmp_path):
    (tmp_path / 'CEREWORLD_WAVE11_STEP_PRM_V2_RECEIPT.json').write_text(json.dumps({'val_auc': 0.6995}), encoding='utf-8')
    (tmp_path / 'CEREWORLD_SIMPLEQA50_HYDE_RERANK_AB.json').write_text(json.dumps({'accuracy': 0.32, 'ece': 0.1375}), encoding='utf-8')
    (tmp_path / 'CEREWORLD_LENS_3WAY_GPU_AB.json').write_text(json.dumps({'streamrender_h3': {'fps': 11.07, 'flicker_excess': 0.0204}}), encoding='utf-8')
    loaded = m.load_live_frontier_metrics(tmp_path)
    assert loaded['step_prm_auc'] == 0.6995 and loaded['simpleqa_acc'] == 0.32 and loaded['streamrender_fps'] == 11.07

    ledger = tmp_path / 'frontier_ledger.jsonl'
    rep = m.run_frontier_rsi_cycle(
        telemetry_dir=tmp_path,
        ledger_path=ledger,
        execute_fixes=True,
        dispatch_fn=lambda t: {'ok': True},
        ab_gate_fn=lambda t, d: {'ok': t['id'] != 'simpleqa_below_frontier', 'wrong_acc': 0, 'why': 'ece_regressed'},
        now_ts=200000.0,
    )
    assert rep['ok'] is True and rep['wrong_acc'] == 0
    by_id = {r['id']: r for r in rep['results']}
    assert by_id['step_prm_below_frontier']['promoted'] is True
    assert by_id['simpleqa_below_frontier']['promoted'] is False and by_id['simpleqa_below_frontier']['reason'] == 'ece_regressed'
    assert len([ln for ln in ledger.read_text(encoding='utf-8').splitlines() if ln.strip()]) == 2
