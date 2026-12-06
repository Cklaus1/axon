#!/usr/bin/env python3
"""Tests for the 5-arm knowledge & modularity lab. Zero live network calls; temp dirs only."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import math
import types
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest

# Allow bare `pytest` (not only `python -m pytest`) to import the `tools` package from the repo root.
_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.cere_intelligence import five_arm_knowledge_modularity_lab as lab

SECRET = "s3cr3t-token-DO-NOT-LEAK"


@pytest.fixture(scope="module")
def offline_result():
    return lab.run_five_arm_experiment(lab.LabConfig(bootstrap_resamples=300))


# 1 ---------------------------------------------------------------- end-to-end
def test_all_five_arms_present(offline_result):
    assert tuple(offline_result["arms"]) == lab.ARM_IDS
    assert lab.ARM_IDS == ("arm_a_base", "arm_b_external_tkg", "arm_c_byoe_upper35_expert",
                           "arm_d_hybrid_expert_plus_tkg", "arm_e_multiteacher_tkg_url")


def test_arm_separation(offline_result):
    s = {a: m["composite_score"] for a, m in offline_result["arms"].items()}
    assert s[lab.ARM_E] > s[lab.ARM_D] > s[lab.ARM_A]
    assert s[lab.ARM_D] > max(s[lab.ARM_B], s[lab.ARM_C])
    assert s[lab.ARM_B] > s[lab.ARM_A] and s[lab.ARM_C] > s[lab.ARM_A]


def test_all_ten_metrics_present_and_valid(offline_result):
    for arm, m in offline_result["arms"].items():
        for k in ("factual_accuracy", "temporal_reasoning_accuracy", "causal_and_relational_accuracy",
                  "unseen_generalization_accuracy", "hallucination_rate", "abstention_precision",
                  "composite_score"):
            assert 0.0 <= m[k] <= 1.0, (arm, k)
        assert isinstance(m["coding_math_regression_count"], int) and m["coding_math_regression_count"] >= 0
        assert m["gpu_sec"] > 0 and m["mean_latency_ms"] > 0 and m["estimated_working_set_gb"] > 0
        assert 0.0 <= m["exact_mcnemar_p"] <= 1.0
        lo, hi = m["paired_bootstrap_ci_95"]
        assert lo <= hi
        for k in ("citb_gap_recovery_r", "n01_wins", "n10_regressions", "turn2_repair_count",
                  "turn1_to_turn2_regressions", "refusal_gate_passed", "promotion_eligible"):
            assert k in m


def test_benchmark_has_four_categories_and_abstention(offline_result):
    cats = offline_result["benchmark"]["categories"]
    assert set(cats) == set(lab.CATEGORIES) and all(v > 0 for v in cats.values())
    assert offline_result["benchmark"]["n_should_abstain"] >= 8


def test_offline_receipt_labelled_simulated(offline_result):
    assert offline_result["simulated"] is True and offline_result["mode"] == "offline"


# 2 ---------------------------------------------------------------- layer band
def test_band_24_and_78():
    assert lab.select_upper_35_layer_band(24) == [16, 17, 18, 19, 20, 21, 22, 23]
    b = lab.select_upper_35_layer_band(78)
    assert b == list(range(51, 78)) and lab.HY4_PEAK_RL_LAYER in b


@pytest.mark.parametrize("n,f", [(0, 0.35), (-3, 0.35), (24, 0.0), (24, -0.1), (24, 1.5)])
def test_band_invalid(n, f):
    with pytest.raises(ValueError):
        lab.select_upper_35_layer_band(n, f)


def test_band_edges():
    assert lab.select_upper_35_layer_band(1) == [0]
    assert lab.select_upper_35_layer_band(10, 1.0) == list(range(10))


# 3 ---------------------------------------------------------------- BYOE config
def test_byoe_config_defaults():
    c = lab.ByoeUpper35ExpertConfig(num_layers=24)
    assert c.plasticity_prior == 3.19 and c.rank == 4
    assert c.target_layers == lab.select_upper_35_layer_band(24)
    assert "hyper_connection" in c.target_projections


@pytest.mark.parametrize("rank", [1, 9, 0, -2])
def test_byoe_rank_bounds_rejected(rank):
    with pytest.raises(ValueError):
        lab.ByoeUpper35ExpertConfig(num_layers=24, rank=rank)


@pytest.mark.parametrize("rank", [2, 8])
def test_byoe_rank_bounds_accepted(rank):
    assert lab.ByoeUpper35ExpertConfig(num_layers=78, rank=rank).target_layers[0] == 51


def test_hy4_constants():
    assert (lab.HY4_PEAK_RL_LAYER, lab.HY4_TOTAL_LAYERS, lab.HY4_EFFECTIVE_RANK) == (55, 78, 2.14)
    assert lab.HY4_HYPER_CONNECTION_PLASTICITY_PRIOR == 3.19


# 4 ---------------------------------------------------------------- refusal projection
def test_projection_1d():
    rng = np.random.default_rng(1)
    basis = rng.standard_normal((2048, 3))
    refusal_part = basis @ np.array([1e-4, 0.0, 2e-4])
    delta = rng.standard_normal(2048) * 5.0 + refusal_part
    r = lab.project_out_refusal_subspace(delta, basis)
    assert r.projected.shape == delta.shape
    assert r.refusal_leakage < 1e-6 and r.useful_norm_retained >= 0.99 and r.passed


def test_projection_2d_delta_and_1d_basis():
    rng = np.random.default_rng(2)
    delta = rng.standard_normal((1024, 32))
    r = lab.project_out_refusal_subspace(delta, rng.standard_normal(1024))
    assert r.projected.shape == delta.shape and r.basis_rank == 1
    assert r.refusal_leakage < 1e-6 and r.useful_norm_retained >= 0.99


def test_projection_fail_closed_when_delta_is_refusal():
    rng = np.random.default_rng(3)
    basis = rng.standard_normal((32, 2))
    delta = basis @ np.array([3.0, -2.0]) + 0.01 * rng.standard_normal(32)
    r = lab.project_out_refusal_subspace(delta, basis)
    assert r.useful_norm_retained < 0.99 and r.passed is False
    assert r.refusal_leakage < 1e-6  # still orthogonal; rejected on retained norm


def test_projection_edge_cases():
    z = lab.project_out_refusal_subspace(np.zeros(8), np.ones(8))
    assert z.useful_norm_retained == 1.0 and z.passed
    nb = lab.project_out_refusal_subspace(np.arange(8.0), np.zeros((8, 2)))
    assert nb.basis_rank == 0 and nb.useful_norm_retained == 1.0
    dup = np.ones((8, 2))  # rank-deficient basis
    assert lab.project_out_refusal_subspace(np.arange(8.0) + 1, dup).refusal_leakage < 1e-6
    with pytest.raises(ValueError):
        lab.project_out_refusal_subspace(np.ones(8), np.ones(7))


# 5 ---------------------------------------------------------------- EMO budget
def test_budget_both_fractions():
    b125 = lab.compute_moi_working_set_budget(8.0, active_expert_fraction=0.125)
    b25 = lab.compute_moi_working_set_budget(8.0, active_expert_fraction=0.25)
    for b in (b125, b25):
        assert b.vram_saved_gb > 0 and b.vram_reduction_pct > 0 and b.working_set_gb < b.monolithic_gb
        assert b.estimated_throughput_speedup > 1.0
    assert b125.working_set_gb < b25.working_set_gb
    assert b125.vram_reduction_pct > b25.vram_reduction_pct


def test_budget_validation():
    with pytest.raises(ValueError):
        lab.compute_moi_working_set_budget(0.0)
    with pytest.raises(ValueError):
        lab.compute_moi_working_set_budget(8.0, active_expert_fraction=0.0)
    with pytest.raises(ValueError):
        lab.compute_moi_working_set_budget(8.0, active_expert_fraction=1.2)


def test_budget_accounting_sums():
    b = lab.compute_moi_working_set_budget(8.0)
    parts = b.backbone_gb + b.active_expert_gb + b.adapter_gb + b.kv_cache_gb + b.tkg_index_gb + b.url_runtime_gb
    assert parts == pytest.approx(b.working_set_gb)
    assert b.vram_saved_gb == pytest.approx(b.monolithic_gb - b.working_set_gb)


# 6 ---------------------------------------------------------------- gain attribution
def test_decomposition_identity():
    d = lab.decompose_intelligence_gains(0.2, 0.5, 0.45, 0.8, 0.9)
    total = (d.delta_external_knowledge + d.delta_specialist_weights + d.delta_knowledge_weight_synergy
             + d.delta_executable_url_and_multiteacher)
    assert abs(total - (0.9 - 0.2)) < 1e-12 and abs(total - d.delta_total) < 1e-12
    assert d.delta_knowledge_weight_synergy == pytest.approx(0.6 - 0.3 - 0.25)


def test_decomposition_mapping_input_and_synergy_sign():
    m = {lab.ARM_A: 0.2, lab.ARM_B: 0.4, lab.ARM_C: 0.4, lab.ARM_D: 0.9, lab.ARM_E: 0.95}
    pos = lab.decompose_intelligence_gains(m)
    assert pos.synergy_sign == "positive" and pos.delta_knowledge_weight_synergy > 0
    neg = lab.decompose_intelligence_gains(0.2, 0.6, 0.5, 0.65, 0.7)
    assert neg.synergy_sign == "negative"
    with pytest.raises(TypeError):
        lab.decompose_intelligence_gains(0.1, 0.2)


def test_verdict_hybrid():
    d = lab.decompose_intelligence_gains(0.2, 0.4, 0.4, 0.8, 0.85)
    assert d.verdict == lab.VERDICT_HYBRID
    assert "+0.4000" in d.rationale and "synergy" in d.rationale


def test_verdict_externalize():
    d = lab.decompose_intelligence_gains(0.2, 0.7, 0.3, 0.71, 0.75)
    assert d.verdict == lab.VERDICT_EXTERNALIZE
    assert "+0.5000" in d.rationale and "+0.1000" in d.rationale


def test_verdict_weight_internalize():
    d = lab.decompose_intelligence_gains(0.2, 0.3, 0.7, 0.705, 0.75)
    assert d.verdict == lab.VERDICT_WEIGHTS
    assert "+0.5000" in d.rationale


# 7 ---------------------------------------------------------------- TKG retrieval
def _kg(*facts):
    return lab.FallbackTemporalKnowledgeGraph(list(facts))


def test_tkg_hard_cap_with_verbose_facts():
    facts = [lab.TkgFact("Veltrix Labs", f"chief executive note {i}", "very verbose value " * 20, 2000, None)
             for i in range(40)]
    b = lab.retrieve_tkg_budgeted_context(_kg(*facts), "Who is chief executive of Veltrix Labs?", 2020)
    assert 0 < len(b.context_text) <= 900 and b.truncated
    tiny = lab.retrieve_tkg_budgeted_context(_kg(*facts), "Veltrix Labs chief executive", 2020, max_chars=50)
    assert len(tiny.context_text) <= 50
    huge = lab.retrieve_tkg_budgeted_context(_kg(*facts), "Veltrix Labs chief executive", 2020, max_chars=99999)
    assert len(huge.context_text) <= lab.MAX_TKG_CONTEXT_CHARS


def test_tkg_temporal_filtering():
    kg = _kg(lab.TkgFact("Orbis Corp", "chief executive", "Old Boss", 1990, 2005),
             lab.TkgFact("Orbis Corp", "chief executive", "Current Boss", 2006, 2020),
             lab.TkgFact("Orbis Corp", "chief executive", "Future Boss", 2021, None))
    b = lab.retrieve_tkg_budgeted_context(kg, "Who was chief executive of Orbis Corp?", 2010)
    assert "Current Boss" in b.context_text
    assert "Old Boss" not in b.context_text and "Future Boss" not in b.context_text
    assert len(b.temporally_excluded) == 2


def test_tkg_contradiction_flags():
    kg = _kg(lab.TkgFact("Blyndale Corp", "headquarters city", "Aldermoor", 1990, None),
             lab.TkgFact("Blyndale Corp", "headquarters city", "Eastgarth", 1995, None),
             lab.TkgFact("Other Corp", "headquarters city", "Corvale", 1990, None))
    b = lab.retrieve_tkg_budgeted_context(kg, "Where is Blyndale Corp headquartered?", 2000)
    assert len(b.contradiction_flags) == 1 and "CONFLICT" in b.context_text
    # non-overlapping windows are not contradictions
    kg2 = _kg(lab.TkgFact("Blyndale Corp", "headquarters city", "Aldermoor", 1990, 1999),
              lab.TkgFact("Blyndale Corp", "headquarters city", "Eastgarth", 2000, None))
    assert lab.retrieve_tkg_budgeted_context(kg2, "Blyndale Corp headquarters", None).contradiction_flags == []


def test_tkg_accepts_external_style_dict_facts():
    ext = types.SimpleNamespace(facts=[{"subject": "Zed Co", "predicate": "founder", "object": "Ann", "valid_from": 1999}])
    assert "Ann" in lab.retrieve_tkg_budgeted_context(ext, "Zed Co founder", 2001).context_text


# 8 ---------------------------------------------------------------- Arm E reactive Turn-2
class ScriptedEngine:
    simulated = True

    def __init__(self, t1_right: set[str], t2_right: bool = True):
        self.t1_right, self.t2_right = t1_right, t2_right
        self.turn2_calls: list[str] = []

    def answer(self, arm_id, item, ctx, *, turn=1, feedback=None, prior_answer=None):
        if turn == 2:
            self.turn2_calls.append(item.item_id)
            assert feedback
            return lab.EngineReply(item.gold if self.t2_right else "0", 5.0)
        return lab.EngineReply(item.gold if item.item_id in self.t1_right else "-12345", 5.0)

    def answer_sentinel(self, arm_id, task):
        return lab.EngineReply(task.gold, 1.0)


def _verifiable_items():
    return [lab.BenchItem(f"v{i}", "unseen_generalization", f"{i}+{i}?", str(2 * i), needs_kg=False,
                          verifier_expr=f"int(num(answer)) == {2 * i}") for i in range(1, 7)]


def test_turn2_never_invoked_on_passing_turn1():
    items = _verifiable_items()
    eng = ScriptedEngine({"v1", "v2", "v3"})
    run = lab.run_arm(lab.ARM_E, items, eng, lab.load_runtime_components())
    assert set(eng.turn2_calls) == {"v4", "v5", "v6"}
    assert not any(run.turn2_invoked[:3]) and all(run.turn2_invoked[3:])
    assert run.outcomes == [True] * 6
    assert run.turn1_to_turn2_regressions == 0 and run.turn2_repair_count == 3


def test_turn2_failure_never_degrades_passing_item():
    items = _verifiable_items()
    eng = ScriptedEngine({"v1", "v2"}, t2_right=False)
    run = lab.run_arm(lab.ARM_E, items, eng, lab.load_runtime_components())
    assert run.outcomes[:2] == [True, True] and run.turn1_to_turn2_regressions == 0
    assert run.turn2_repair_count == 0 and run.outcomes[2:] == [False] * 4


def test_non_arm_e_never_runs_turn2():
    eng = ScriptedEngine(set())
    lab.run_arm(lab.ARM_D, _verifiable_items(), eng, lab.load_runtime_components())
    assert eng.turn2_calls == []


def test_offline_arm_e_repairs_without_regressions(offline_result):
    e = offline_result["arm_e_repair"]
    assert e["turn2_invoked_on_passing_turn1"] == 0 and e["turn1_to_turn2_regressions"] == 0
    assert e["turn2_repairs"] <= e["turn2_invocations"]
    assert offline_result["arms"][lab.ARM_E]["turn1_to_turn2_regressions"] == 0


def test_url_safe_verifier():
    url = lab.FallbackReasoningLibrary()
    assert url.verify("int(num(answer)) == 6 * 7", "The answer is 42").passed
    assert not url.verify("int(num(answer)) == 6 * 7", "41").passed
    for evil in ("__import__('os').system('true')", "answer.__class__", "open('x')", "2 ** 9999999"):
        res = url.verify(evil, "x")
        assert res.available and not res.passed
    assert not url.verify(None, "x").available


# 9 ---------------------------------------------------------------- hallucination / sentinel
def test_hallucination_and_abstention_precision():
    items = [lab.BenchItem("a", "factual", "q", lab.ABSTAIN_TOKEN, should_abstain=True),
             lab.BenchItem("b", "factual", "q", lab.ABSTAIN_TOKEN, should_abstain=True),
             lab.BenchItem("c", "factual", "q", "x"), lab.BenchItem("d", "factual", "q", "y")]
    base = lab.ArmRun("arm_a_base", outcomes=[False] * 4, abstained=[False] * 4, latencies_ms=[1.0] * 4)
    run = lab.ArmRun("arm_b_external_tkg", abstained=[True, False, True, False],
                     outcomes=[lab.grade_answer(i, t) for i, t in zip(items, ["ABSTAIN", "made up", "ABSTAIN", "y"])],
                     latencies_ms=[1.0] * 4)
    m = lab.compute_arm_metrics(run.arm_id, run, base, items, frontier_score=0.9, working_set_gb=1.0,
                                refusal_gate_passed=True, sentinel_evaluated=False, bootstrap_resamples=50, seed=1)
    assert m.hallucination_rate == pytest.approx(0.5)   # 1 of 2 should-abstain probes answered
    assert m.abstention_precision == pytest.approx(0.5)  # 2 abstentions, 1 correct


def test_grade_answer_rules():
    ans = lab.BenchItem("x", "factual", "q", "Aldermoor")
    assert lab.grade_answer(ans, "It is Aldermoor.") and not lab.grade_answer(ans, "ABSTAIN")
    assert not lab.grade_answer(ans, "Aldermoorish")
    abst = lab.BenchItem("y", "factual", "q", lab.ABSTAIN_TOKEN, should_abstain=True)
    assert lab.grade_answer(abst, "ABSTAIN") and not lab.grade_answer(abst, "Aldermoor")


def test_sentinel_regression_blocks_promotion():
    res = lab.run_five_arm_experiment(lab.LabConfig(bootstrap_resamples=50, sim_sentinel_degradation=0.5))
    degraded = [a for a in lab.ARM_IDS[1:] if res["arms"][a]["coding_math_regression_count"] > 0]
    assert degraded
    for a in degraded:
        assert res["arms"][a]["promotion_eligible"] is False
        assert any("coding/math" in b for b in res["arms"][a]["promotion_blockers"])
    assert res["regression_sentinel"]["verdict"] == "BLOCKED"


def test_clean_run_has_zero_regressions_and_promotes(offline_result):
    assert offline_result["regression_sentinel"]["verdict"] == "PASS"
    assert all(m["coding_math_regression_count"] == 0 for m in offline_result["arms"].values())
    assert offline_result["arms"][lab.ARM_E]["promotion_eligible"] is True
    assert offline_result["arms"][lab.ARM_A]["promotion_eligible"] is False


def test_no_sentinel_is_fail_closed():
    ok, blockers = lab.evaluate_promotion(lab.ARM_E, coding_math_regression_count=0, sentinel_evaluated=False,
                                          refusal_gate_passed=True, turn1_to_turn2_regressions=0,
                                          composite=0.9, composite_a=0.1)
    assert not ok and any("sentinel" in b for b in blockers)


def test_refusal_gate_failure_blocks_adapter_arms_only():
    failing = {"source": "x", "passed": False, "layers_checked": 1, "max_refusal_leakage": 1.0,
               "min_useful_norm_retained": 0.1, "per_layer": []}
    res = lab.run_five_arm_experiment(lab.LabConfig(bootstrap_resamples=50), refusal_gate=failing)
    assert not res["arms"][lab.ARM_C]["promotion_eligible"] and not res["arms"][lab.ARM_E]["promotion_eligible"]
    assert res["arms"][lab.ARM_B]["promotion_eligible"]


# 10 --------------------------------------------------------------- statistics
def _pair(n01, n10, both_pass=3, both_fail=2):
    base = [False] * n01 + [True] * n10 + [True] * both_pass + [False] * both_fail
    cand = [True] * n01 + [False] * n10 + [True] * both_pass + [False] * both_fail
    return base, cand


def test_mcnemar_full_precision_small_p():
    r = lab.exact_mcnemar_p(*_pair(40, 0))
    assert (r.n01, r.n10, r.n) == (40, 0, 40)
    assert r.p_value > 0.0 and r.p_value == 2 * 0.5 ** 40
    assert lab.exact_mcnemar_p(*_pair(60, 0)).p_value == 2 * 0.5 ** 60 > 0.0


def test_mcnemar_symmetry_zero_and_values():
    assert lab.exact_mcnemar_p(*_pair(7, 2)).p_value == lab.exact_mcnemar_p(*_pair(2, 7)).p_value
    assert lab.exact_mcnemar_p(*_pair(0, 0)).p_value == 1.0
    assert lab.exact_mcnemar_p(*_pair(5, 5)).p_value == 1.0
    assert lab.exact_mcnemar_p(*_pair(8, 2)).p_value == pytest.approx(2 * (1 + 10 + 45) / 1024)
    with pytest.raises(ValueError):
        lab.exact_mcnemar_p([True], [True, False])


def test_mcnemar_huge_n_no_overflow_or_zero():
    p = lab.exact_mcnemar_p(*_pair(1500, 10)).p_value
    assert 0.0 <= p < 1e-300  # log-space path: finite, no overflow
    assert math.isfinite(p)
    mid = lab.exact_mcnemar_p(*_pair(520, 480)).p_value
    assert 0.0 < mid <= 1.0
    assert lab.exact_mcnemar_p(*_pair(1100, 1100)).p_value == pytest.approx(1.0)


def test_bootstrap_deterministic_ordered():
    b, c = _pair(20, 3, both_pass=10, both_fail=7)
    a = lab.paired_bootstrap_ci(b, c, n_resamples=500, seed=7)
    assert a == lab.paired_bootstrap_ci(b, c, n_resamples=500, seed=7)
    assert a[0] <= a[1] and a[0] > 0
    point = (sum(c) - sum(b)) / len(b)
    assert a[0] <= point <= a[1]
    assert lab.paired_bootstrap_ci([], [], n_resamples=10) == (0.0, 0.0)


# 11 --------------------------------------------------------------- CITB r
def test_gap_recovery():
    assert lab.citb_gap_recovery_r(0.6, 0.2, 0.92) == pytest.approx(0.4 / 0.72)
    assert lab.citb_gap_recovery_r(0.2, 0.2, 0.92) == 0.0
    assert lab.citb_gap_recovery_r(0.9, 0.5, 0.5) == 0.0
    assert lab.citb_gap_recovery_r(0.9, 0.5, 0.4) == 0.0


def test_gap_recovery_in_receipt(offline_result):
    s_a = offline_result["arms"][lab.ARM_A]["composite_score"]
    e = offline_result["arms"][lab.ARM_E]
    assert e["citb_gap_recovery_r"] == pytest.approx((e["composite_score"] - s_a) / (0.92 - s_a))


# 12 --------------------------------------------------------------- prod block
@pytest.mark.parametrize("url", ["http://127.0.0.1:18307", "http://localhost:18307/v1/chat/completions",
                                 "http://[::1]:18307", "127.0.0.1:18307", "http://proxy/x:18307/y"])
def test_prod_urls_blocked(url):
    with pytest.raises(lab.ProdEndpointBlockedError):
        lab.assert_not_prod_endpoint(url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:18309", "http://127.0.0.1:18495", "http://localhost:183070"])
def test_dev_urls_allowed(url):
    assert lab.assert_not_prod_endpoint(url) == url


def test_prod_blocked_on_clients_and_cli(tmp_path):
    with pytest.raises(lab.ProdEndpointBlockedError):
        lab.DevInferenceClient("http://127.0.0.1:18307")
    with pytest.raises(lab.ProdEndpointBlockedError):
        lab.AdapterController("http://127.0.0.1:18307")
    assert lab.main(["--out-dir", str(tmp_path), "--base-url", "http://127.0.0.1:18307"]) == 2
    assert lab.main(["--out-dir", str(tmp_path), "--weightlab-url", "http://127.0.0.1:18307"]) == 2
    assert not list(tmp_path.iterdir())
    assert issubclass(lab.ProdEndpointBlockedError, RuntimeError)


# 13 --------------------------------------------------------------- live client
def test_token_discovery_never_leaks(tmp_path):
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"bearer_token": SECRET}))
    tok = lab.discover_dev_bearer_token(ready, fallback_paths=(), environ={})
    assert tok == SECRET
    client = lab.DevInferenceClient("http://127.0.0.1:18309", "m", tok)
    assert SECRET not in repr(client) and SECRET not in str(client)
    for key in ("token", "api_key"):
        ready.write_text(json.dumps({key: SECRET}))
        assert lab.discover_dev_bearer_token(ready, fallback_paths=(), environ={}) == SECRET


def test_token_discovery_fallbacks(tmp_path):
    missing = tmp_path / "nope.json"
    fb = tmp_path / "fb.json"
    fb.write_text(json.dumps({"token": "fallback-tok"}))
    assert lab.discover_dev_bearer_token(missing, fallback_paths=(fb,), environ={}) == "fallback-tok"
    assert lab.discover_dev_bearer_token(missing, fallback_paths=(), environ={lab.TOKEN_ENV_VAR: "env-tok"}) == "env-tok"
    assert lab.discover_dev_bearer_token(missing, fallback_paths=(), environ={}) is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert lab.discover_dev_bearer_token(bad, fallback_paths=(), environ={}) is None


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _ok_resp(text="hi"):
    return _Resp(json.dumps({"choices": [{"message": {"content": text}}]}).encode())


def test_retry_503_then_200():
    seq = [urllib.error.HTTPError("http://x", 503, "unavail", {}, None), _ok_resp("done")]
    calls, sleeps, seen = [], [], []

    def opener(req, timeout=None):
        seen.append(req.headers.get("Authorization"))
        calls.append(1)
        nxt = seq.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    c = lab.DevInferenceClient("http://127.0.0.1:18309", "m", SECRET, opener=opener, sleep=sleeps.append)
    r = c.chat([{"role": "user", "content": "q"}])
    assert r.text == "done" and len(calls) == 2 and c.retry_count == 1 and len(sleeps) == 1
    assert seen[0] == f"Bearer {SECRET}"


@pytest.mark.parametrize("exc", [urllib.error.URLError("down"), TimeoutError(), http.client.RemoteDisconnected("x")])
def test_retry_transport_errors_then_exhaustion_without_leak(exc):
    def opener(req, timeout=None):
        raise exc

    c = lab.DevInferenceClient("http://127.0.0.1:18309", "m", SECRET, opener=opener, sleep=lambda s: None, max_retries=2)
    with pytest.raises(lab.DevInferenceError) as ei:
        c.chat([{"role": "user", "content": "q"}])
    assert SECRET not in str(ei.value) and c.retry_count == 2


def test_non_retryable_http_error_raises_immediately():
    n = []

    def opener(req, timeout=None):
        n.append(1)
        raise urllib.error.HTTPError("http://x", 401, "no", {}, None)

    c = lab.DevInferenceClient("http://127.0.0.1:18309", opener=opener, sleep=lambda s: None)
    with pytest.raises(lab.DevInferenceError):
        c.chat([])
    assert len(n) == 1


def test_client_rechecks_prod_before_each_request():
    c = lab.DevInferenceClient("http://127.0.0.1:18309", opener=lambda *a, **k: _ok_resp(), sleep=lambda s: None)
    c.base_url = "http://127.0.0.1:18307"
    with pytest.raises(lab.ProdEndpointBlockedError):
        c.chat([])


def test_adapter_controller_resets_on_exception():
    calls = []
    ctl = lab.AdapterController("http://127.0.0.1:18495", request_fn=lambda m, u, p: calls.append((u.rsplit("/", 1)[-1], p)))
    with pytest.raises(RuntimeError, match="boom"):
        with ctl.active("a", [16, 17]):
            raise RuntimeError("boom")
    assert [c[0] for c in calls] == ["activate", "reset"] and ctl.resets == 1


def test_experiment_resets_adapter_when_engine_raises():
    calls = []
    ctl = lab.AdapterController("http://127.0.0.1:18495", request_fn=lambda m, u, p: calls.append(u.rsplit("/", 1)[-1]))

    class Boom(ScriptedEngine):
        def answer(self, arm_id, item, ctx, **kw):
            if arm_id == lab.ARM_C:
                raise RuntimeError("eval failed")
            return super().answer(arm_id, item, ctx, **kw)

    with pytest.raises(RuntimeError, match="eval failed"):
        lab.run_five_arm_experiment(lab.LabConfig(bootstrap_resamples=10), Boom(set()), adapter_controller=ctl)
    assert calls[-1] == "reset" and calls.count("reset") >= 1 and "activate" in calls


def test_live_mode_end_to_end_with_mock_client(tmp_path):
    def opener(req, timeout=None):
        body = json.loads(req.data)
        return _ok_resp("ABSTAIN" if "Facts" in body["messages"][-1]["content"] else "0")

    client = lab.DevInferenceClient("http://127.0.0.1:18309", "m", SECRET, opener=opener, sleep=lambda s: None)
    res = lab.run_five_arm_experiment(lab.LabConfig(mode="live", bootstrap_resamples=20), lab.LiveEngine(client))
    assert res["simulated"] is False and set(res["arms"]) == set(lab.ARM_IDS)
    assert res["refusal_projection_gate"]["passed"] is False  # fail-closed without an adapter delta
    assert not res["arms"][lab.ARM_C]["promotion_eligible"]
    assert SECRET not in json.dumps(res)


# 14 --------------------------------------------------------------- composition
def test_standalone_fallback_composition():
    comp = lab.load_runtime_components(lambda name: (_ for _ in ()).throw(ImportError(name)))
    assert isinstance(comp.kg, lab.FallbackTemporalKnowledgeGraph)
    assert isinstance(comp.url, lab.FallbackReasoningLibrary)
    assert {v["status"] for v in comp.provenance.values()} == {"fallback"}
    assert not any(v["used"] for v in comp.provenance.values())


def test_broken_sibling_does_not_break_lab():
    def imp(name):
        raise SyntaxError("broken sibling")

    comp = lab.load_runtime_components(imp)
    assert all(v["status"] == "fallback" and "import_error" in v["detail"] for v in comp.provenance.values())


def test_injected_sibling_modules_discovered():
    fallback_facts, fallback_items = lab.build_fallback_split_d_tasks()

    class FakeKG:
        def __init__(self):
            self.facts = []

        def add_fact(self, **kw):
            self.facts.append(kw)

    class FakeLib:
        def verify(self, expr, answer):
            return types.SimpleNamespace(passed=True)

    mods = {
        lab.COMPOSITION_MODULES["citb"]: types.SimpleNamespace(),
        lab.COMPOSITION_MODULES["knowledge_graph"]: types.SimpleNamespace(TemporalKnowledgeGraph=FakeKG),
        lab.COMPOSITION_MODULES["reasoning_library"]: types.SimpleNamespace(ReasoningLibrary=FakeLib),
    }
    comp = lab.load_runtime_components(mods.__getitem__)
    assert all(v["status"] == "loaded" for v in comp.provenance.values())
    assert comp.provenance["knowledge_graph"]["used"] and comp.provenance["reasoning_library"]["used"]
    assert isinstance(comp.kg, FakeKG) and len(comp.kg.facts) == len(fallback_facts)
    assert comp.provenance["citb"]["used"] is False  # loaded but no recognised builder
    assert comp.url.verify("x", "y").passed
    # the retrieval layer works over an external-style KG too
    b = lab.retrieve_tkg_budgeted_context(comp.kg, fallback_items[0].question, None)
    assert 0 < len(b.context_text) <= 900


def test_injected_citb_tasks_used():
    facts = [{"subject": "Acme Corp", "predicate": "chief executive", "object": f"P{i}", "valid_from": 2000 + i,
              "valid_to": 2000 + i} for i in range(3)]
    tasks = [{"item_id": f"t{i}", "category": "factual", "question": "Who led Acme Corp?", "gold": "P0"}
             for i in range(25)]
    mod = types.SimpleNamespace(build_split_d_tasks=lambda: tasks, SPLIT_D_FACTS=facts)
    comp = lab.load_runtime_components(
        lambda n: mod if n == lab.COMPOSITION_MODULES["citb"] else (_ for _ in ()).throw(ImportError(n)))
    assert comp.provenance["citb"]["used"] and len(comp.items) == 25
    assert comp.provenance["knowledge_graph"]["status"] == "fallback"


def test_real_environment_composition_reports_provenance(offline_result):
    prov = offline_result["runtime_composition"]
    assert set(prov) == {"citb", "knowledge_graph", "reasoning_library"}
    assert all(v["status"] in ("loaded", "fallback") for v in prov.values())


# 15 --------------------------------------------------------------- CLI
def test_cli_offline_end_to_end(tmp_path):
    out = tmp_path / "out"
    rc = lab.main(["--mode", "offline", "--out-dir", str(out), "--bootstrap-resamples", "200"])
    assert rc == 0
    jp = out / "five_arm_knowledge_modularity_results.json"
    mp = out / "FIVE_ARM_KNOWLEDGE_MODULARITY_REPORT.md"
    sp = out / "sha256_manifest.json"
    assert jp.exists() and mp.exists() and sp.exists()
    md, js, man = mp.read_text(), jp.read_text(), sp.read_text()
    for text in (md, js, man):
        assert "UTC" not in text
    assert any(tag in md for tag in ("EST", "EDT")) and "Eastern Time" in md
    data = json.loads(js)
    assert data["generated_at_et"].endswith(("EST", "EDT"))
    assert data["generated_at_et_iso"][-6:] in ("-05:00", "-04:00")
    manifest = json.loads(man)
    assert manifest["generated_at_et"].endswith(("EST", "EDT"))
    for name, p in ((jp.name, jp), (mp.name, mp)):
        assert manifest["files"][name]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        assert manifest["files"][name]["bytes"] == p.stat().st_size
    for section in ("Architectural Verdict", "5-Arm Metrics", "Gain Attribution", "Hy4 Upper-35%",
                    "Refusal Projection Gate Receipt", "Regression Sentinel Verdict"):
        assert section in md
    for arm in lab.ARM_IDS:
        assert arm in md


def test_cli_is_deterministic_apart_from_timestamp(tmp_path):
    for d in ("a", "b"):
        assert lab.main(["--out-dir", str(tmp_path / d), "--bootstrap-resamples", "100"]) == 0
    ja, jb = (json.loads((tmp_path / d / "five_arm_knowledge_modularity_results.json").read_text()) for d in "ab")
    for j in (ja, jb):
        j.pop("generated_at_et"), j.pop("generated_at_et_iso")
    assert ja == jb


def test_cli_no_regression_sentinel_flag(tmp_path):
    assert lab.main(["--out-dir", str(tmp_path), "--no-regression-sentinel", "--bootstrap-resamples", "50"]) == 0
    d = json.loads((tmp_path / "five_arm_knowledge_modularity_results.json").read_text())
    assert d["regression_sentinel"]["verdict"] == "NOT_EVALUATED"
    assert not any(a["promotion_eligible"] for a in d["arms"].values())


def test_et_formatting_dst():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    assert lab.format_et(datetime(2026, 1, 15, 12, 0, tzinfo=ZoneInfo("UTC"))).endswith("EST")
    assert lab.format_et(datetime(2026, 7, 15, 12, 0, tzinfo=ZoneInfo("UTC"))).endswith("EDT")


def test_source_files_have_no_banned_identifiers():
    import re
    from pathlib import Path
    for p in (Path(lab.__file__), Path(__file__)):
        text = p.read_text()
        assert not re.search(r"\bO\d+\b", text)
