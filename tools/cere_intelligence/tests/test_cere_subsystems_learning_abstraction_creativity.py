"""Tests for cere/learning, cere/abstraction and cere/creativity (standalone)."""

from __future__ import annotations

import copy
import importlib
import json
import math
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:  # allow plain `pytest` (rootdir is not auto-added)
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence.subsystems import abstraction as A  # noqa: E402
from tools.cere_intelligence.subsystems import creativity as C  # noqa: E402
from tools.cere_intelligence.subsystems import learning as L  # noqa: E402

SUBSYSTEM_DIR = Path(L.__file__).parent
ET_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[-+]0[45]:00$")


def assert_et(ts: str) -> None:
    assert ET_ISO.match(ts), ts
    parsed = datetime.fromisoformat(ts)
    assert parsed.utcoffset() in (timedelta(hours=-5), timedelta(hours=-4))


# ===========================================================================
# learning: function vectors
# ===========================================================================

N, NL, NH, D = 16, 3, 4, 8


@pytest.fixture(scope="module")
def planted():
    rng = np.random.default_rng(1234)
    direction = rng.normal(size=D)
    zero = rng.normal(scale=0.1, size=(N, NL, NH, D))
    few = zero + rng.normal(scale=0.6, size=zero.shape)  # incoherent noise everywhere
    few[:, 1, 2, :] = zero[:, 1, 2, :] + 2.0 * direction + rng.normal(scale=0.05, size=(N, D))
    few[:, 2, 0, :] = zero[:, 2, 0, :] + 1.0 * direction + rng.normal(scale=0.05, size=(N, D))
    return few, zero, direction


def test_scores_planted_head_top_and_noise_near_zero(planted):
    few, zero, _ = planted
    scores = L.FunctionVectorExtractor().compute_head_causal_effects(few, zero)
    assert len(scores) == NL * NH
    ranked = sorted(scores, key=lambda s: -s.indirect_effect)
    assert (ranked[0].layer, ranked[0].head) == (1, 2)
    assert (ranked[1].layer, ranked[1].head) == (2, 0)
    assert ranked[0].cosine_consistency > 0.95
    assert ranked[0].signal_to_noise > 10
    noise = [s for s in scores if (s.layer, s.head) not in ((1, 2), (2, 0))]
    assert max(s.indirect_effect for s in noise) < 0.1 * ranked[0].indirect_effect


def test_extract_vector_aligned_with_task_direction(planted):
    few, zero, direction = planted
    asset = L.FunctionVectorExtractor().extract("t", few, zero, top_k=2)
    assert [(h.layer, h.head) for h in asset.top_heads] == [(1, 2), (2, 0)]
    cos = float(asset.vector @ direction / (asset.norm * np.linalg.norm(direction)))
    assert cos > 0.99
    assert 1.0 < asset.norm / np.linalg.norm(direction) < 2.1  # between the two head magnitudes
    assert asset.n_layers == NL and asset.n_heads == NH and asset.d_head == D
    assert asset.extraction_metadata["method"] == "analytical_cie"
    assert_et(asset.created_at_et)


def test_extract_is_cie_weighted_average_of_top_head_means(planted):
    few, zero, _ = planted
    ex = L.FunctionVectorExtractor()
    asset = ex.extract("t", few, zero, top_k=3)
    delta = few - zero
    w = np.array([h.indirect_effect for h in asset.top_heads])
    expected = sum(wi * delta[:, h.layer, h.head, :].mean(axis=0) for wi, h in zip(w, asset.top_heads)) / w.sum()
    np.testing.assert_allclose(asset.vector, expected, atol=1e-12)


def test_extract_deterministic_and_tie_break_by_layer_head():
    delta = np.ones((3, 2, 2, 4))
    zero = np.zeros_like(delta)
    asset = L.FunctionVectorExtractor().extract("tie", delta, zero, top_k=3)
    assert [(h.layer, h.head) for h in asset.top_heads] == [(0, 0), (0, 1), (1, 0)]
    again = L.FunctionVectorExtractor().extract("tie", delta, zero, top_k=3)
    assert asset.sha256_fingerprint() == again.sha256_fingerprint()


def test_fingerprint_changes_with_vector_and_task(planted):
    few, zero, _ = planted
    ex = L.FunctionVectorExtractor()
    a = ex.extract("t", few, zero, top_k=2)
    b = ex.extract("t2", few, zero, top_k=2)
    c = ex.extract("t", few, zero, top_k=1)
    assert len({a.sha256_fingerprint(), b.sha256_fingerprint(), c.sha256_fingerprint()}) == 3
    assert re.fullmatch(r"[0-9a-f]{64}", a.sha256_fingerprint())


def test_asset_to_dict_is_json_safe_roundtrip(planted):
    few, zero, _ = planted
    asset = L.FunctionVectorExtractor().extract("t", few, zero, top_k=2)
    d = json.loads(json.dumps(asset.to_dict(), allow_nan=False))
    assert d["task_name"] == "t" and len(d["vector"]) == D
    assert d["sha256"] == asset.sha256_fingerprint()
    assert d["norm"] == pytest.approx(asset.norm)


def test_intervention_fn_drives_causal_effect(planted):
    few, zero, _ = planted
    calls = []

    def fn(layer, head, few_h, zero_h):
        calls.append((layer, head))
        assert few_h.shape == zero_h.shape == (N, D)
        return 5.0 if (layer, head) == (0, 3) else 0.01

    ex = L.FunctionVectorExtractor()
    scores = ex.compute_head_causal_effects(few, zero, intervention_fn=fn)
    assert len(calls) == NL * NH and len(set(calls)) == NL * NH
    top = max(scores, key=lambda s: s.indirect_effect)
    assert (top.layer, top.head) == (0, 3)
    asset = ex.extract("t", few, zero, top_k=1, intervention_fn=fn)
    assert asset.extraction_metadata["method"] == "causal_intervention"
    delta_mean = (few - zero)[:, 0, 3, :].mean(axis=0)
    np.testing.assert_allclose(asset.vector, delta_mean)


def test_intervention_fn_non_finite_rejected(planted):
    few, zero, _ = planted
    with pytest.raises(ValueError, match="non-finite"):
        L.FunctionVectorExtractor().compute_head_causal_effects(
            few, zero, intervention_fn=lambda *a: float("nan")
        )


def test_zero_total_weight_falls_back_to_unweighted_mean(planted):
    few, zero, _ = planted
    ex = L.FunctionVectorExtractor()
    asset = ex.extract("t", few, zero, top_k=2, intervention_fn=lambda l, h, f, z: -1.0)
    assert asset.extraction_metadata["cie_weighted_average"] is False
    delta = few - zero
    expected = np.mean([delta[:, h.layer, h.head, :].mean(axis=0) for h in asset.top_heads], axis=0)
    np.testing.assert_allclose(asset.vector, expected)
    assert np.all(np.isfinite(asset.vector))


def test_task_outcomes_reweight_examples():
    rng = np.random.default_rng(5)
    zero = np.zeros((6, 1, 1, 3))
    few = np.zeros((6, 1, 1, 3))
    few[:3, 0, 0] = [1.0, 0.0, 0.0]
    few[3:, 0, 0] = [0.0, 1.0, 0.0]
    few += rng.normal(scale=1e-3, size=few.shape)
    ex = L.FunctionVectorExtractor()
    plain = ex.extract("t", few, zero, top_k=1)
    skew = ex.extract("t", few, zero, top_k=1, task_outcomes=[1, 1, 1, 0, 0, 0])
    # the vector is the plain mean delta, but scoring follows the outcome-weighted examples
    np.testing.assert_allclose(plain.vector, (few - zero)[:, 0, 0].mean(axis=0))
    assert plain.top_heads[0].cosine_consistency < 0.5
    assert skew.top_heads[0].cosine_consistency > 0.9
    assert skew.extraction_metadata["outcome_weighted"] is True
    with pytest.raises(ValueError, match="task_outcomes length"):
        ex.extract("t", few, zero, top_k=1, task_outcomes=[1, 1])
    with pytest.raises(ValueError, match="NaN/Inf"):
        ex.extract("t", few, zero, top_k=1, task_outcomes=[1, 1, 1, np.nan, 0, 0])


@pytest.mark.parametrize("bad", ["nan", "inf", "shape", "ndim", "empty", "dtype"])
def test_extractor_fail_closed_validation(planted, bad):
    few, zero, _ = planted
    f, z = few.copy(), zero.copy()
    if bad == "nan":
        f[0, 0, 0, 0] = np.nan
    elif bad == "inf":
        z[1, 1, 1, 1] = np.inf
    elif bad == "shape":
        z = z[:-1]
    elif bad == "ndim":
        f, z = f[0], z[0]
    elif bad == "empty":
        f, z = f[:0], z[:0]
    elif bad == "dtype":
        f = f.astype(str)
    with pytest.raises(ValueError):
        L.FunctionVectorExtractor().extract("t", f, z)


@pytest.mark.parametrize("k", [0, -1, NL * NH + 1])
def test_extract_rejects_bad_top_k_alpha_name(planted, k):
    few, zero, _ = planted
    ex = L.FunctionVectorExtractor()
    with pytest.raises(ValueError, match="top_k"):
        ex.extract("t", few, zero, top_k=k)
    with pytest.raises(ValueError, match="alpha_default"):
        ex.extract("t", few, zero, alpha_default=float("inf"))
    with pytest.raises(ValueError, match="task_name"):
        ex.extract("", few, zero)


def test_inject_math_no_mutation_and_shapes(planted):
    few, zero, _ = planted
    ex = L.FunctionVectorExtractor()
    asset = ex.extract("t", few, zero, top_k=2, alpha_default=0.5)
    rng = np.random.default_rng(0)
    h1 = rng.normal(size=D)
    h3 = rng.normal(size=(2, 5, D))
    h1_copy, h3_copy = h1.copy(), h3.copy()
    out1 = ex.inject(h1, asset)
    out3 = ex.inject(h3, asset, alpha=2.0)
    np.testing.assert_allclose(out1, h1 + 0.5 * asset.vector)
    np.testing.assert_allclose(out3, h3 + 2.0 * asset.vector)
    assert out3.shape == h3.shape
    np.testing.assert_array_equal(h1, h1_copy)
    np.testing.assert_array_equal(h3, h3_copy)
    np.testing.assert_allclose(ex.inject(h1, asset, alpha=0.0), h1)


@pytest.mark.parametrize("case", ["dim", "nan", "alpha_nan", "alpha_inf", "scalar"])
def test_inject_fail_closed(planted, case):
    few, zero, _ = planted
    ex = L.FunctionVectorExtractor()
    asset = ex.extract("t", few, zero, top_k=1)
    h, alpha = np.zeros(D), None
    if case == "dim":
        h = np.zeros(D + 1)
    elif case == "nan":
        h[2] = np.nan
    elif case == "alpha_nan":
        alpha = float("nan")
    elif case == "alpha_inf":
        alpha = float("inf")
    else:
        h = np.float64(1.0)
    with pytest.raises(ValueError):
        ex.inject(h, asset, alpha)


def test_evaluate_transfer_lift_and_cosine():
    d = 6
    direction = np.zeros(d)
    direction[0] = 1.0
    asset = L.FunctionVectorAsset("sign", direction * 2.0, [], 1, 1, d, 1.0, {}, L.et_now_iso())
    rng = np.random.default_rng(9)
    states = rng.normal(scale=0.3, size=(40, d))
    states[:, 0] = -rng.uniform(0.2, 1.0, size=40)  # all negative on axis 0
    targets = np.ones(40, dtype=int)

    def readout(x):
        return (x[:, 0] > 0).astype(int)

    ooc = rng.normal(scale=0.3, size=(30, d))
    ooc[:, 0] = -rng.uniform(0.2, 1.0, size=30)
    ev = L.FunctionVectorExtractor().evaluate_transfer(
        asset, states, targets, readout, alpha=1.0, ooc_states=ooc, ooc_targets=np.ones(30, dtype=int)
    )
    assert ev.zero_shot_accuracy == 0.0
    assert ev.steered_accuracy == 1.0
    assert ev.zero_shot_transfer_lift == pytest.approx(1.0)
    assert ev.ooc_baseline_accuracy == 0.0 and ev.ooc_steered_accuracy == 1.0
    assert ev.ooc_generalization_lift == pytest.approx(1.0)
    assert 0.3 < ev.mean_cosine_alignment <= 1.0
    # alpha=0 -> no lift, steering is the only cause
    ev0 = L.FunctionVectorExtractor().evaluate_transfer(asset, states, targets, readout, alpha=0.0)
    assert ev0.zero_shot_transfer_lift == 0.0 and ev0.ooc_generalization_lift == 0.0
    assert_et(ev.evaluated_at_et)
    json.dumps(ev.to_dict(), allow_nan=False)


def test_evaluate_transfer_fail_closed():
    asset = L.FunctionVectorAsset("x", np.ones(3), [], 1, 1, 3, 1.0, {}, L.et_now_iso())
    ex = L.FunctionVectorExtractor()
    good = np.zeros((4, 3))
    readout = lambda x: np.zeros(len(x), dtype=int)
    with pytest.raises(ValueError, match="targets"):
        ex.evaluate_transfer(asset, good, np.zeros(3, dtype=int), readout)
    with pytest.raises(ValueError, match="together"):
        ex.evaluate_transfer(asset, good, np.zeros(4, dtype=int), readout, ooc_states=good)
    with pytest.raises(ValueError, match="readout_fn output shape"):
        ex.evaluate_transfer(asset, good, np.zeros(4, dtype=int), lambda x: np.zeros(2))
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        ex.evaluate_transfer(asset, bad, np.zeros(4, dtype=int), readout)


def test_asset_rejects_nonfinite_or_misshaped_vector():
    with pytest.raises(ValueError):
        L.FunctionVectorAsset("x", np.array([1.0, np.nan]), [], 1, 1, 2, 1.0, {}, L.et_now_iso())
    with pytest.raises(ValueError):
        L.FunctionVectorAsset("x", np.ones(3), [], 1, 1, 2, 1.0, {}, L.et_now_iso())


@pytest.mark.parametrize("k", [True, False, np.bool_(True)])
def test_extract_rejects_boolean_top_k(planted, k):
    few, zero, _ = planted
    with pytest.raises(ValueError, match="top_k"):
        L.FunctionVectorExtractor().extract("t", few, zero, top_k=k)


@pytest.mark.parametrize("w1", [1e-18, 1e-13, 0.0])
def test_cosine_consistency_extremely_skewed_weights_no_zero_division(w1):
    d = np.array([[1.0, 0.0], [0.0, 1.0]])
    out = L.FunctionVectorExtractor._cosine_consistency(d, np.array([1.0, w1]))
    assert math.isfinite(out)
    assert out == 0.0


def test_cosine_consistency_balanced_weights_unchanged():
    d = np.array([[1.0, 0.0], [1.0, 0.0]])
    out = L.FunctionVectorExtractor._cosine_consistency(d, np.array([1.0, 1.0]))
    assert out == pytest.approx(1.0)


def test_extract_with_skewed_outcome_weights_does_not_raise(planted):
    few, zero, _ = planted
    n = few.shape[0]
    outcomes = [1.0] + [1e-18] * (n - 1)
    asset = L.FunctionVectorExtractor().extract("t", few, zero, task_outcomes=outcomes)
    assert np.all(np.isfinite(asset.vector))


# ===========================================================================
# learning: rule induction
# ===========================================================================


def make_examples(family, params, pairs):
    fn = L._FAMILY_FNS[family]
    return [L.SymbolicExample((x, y), int(fn(params, x, y))) for x, y in pairs]


def test_zero_shot_returns_baseline_default():
    rule = L.RuleInductionEngine().induce([])
    assert rule.exact_match_train is False
    assert rule.evaluate_fn((7, 3)) == 7  # baseline passes first operand through
    assert rule.train_accuracy == 0.0


@pytest.mark.parametrize("fam", list(L.FAMILIES))
def test_zero_shot_respects_allowed_families(fam):
    rule = L.RuleInductionEngine().induce([], allowed_families=[fam])
    assert rule.family == fam
    assert rule.evaluate_fn((7, 3)) == 7


def test_zero_shot_excluding_bilinear_shift_uses_first_allowed():
    fams = [f for f in L.FAMILIES if f != "bilinear_shift"]
    rule = L.RuleInductionEngine().induce([], allowed_families=fams)
    assert rule.family == fams[0] != "bilinear_shift"


def test_feedback_auto_pick_excludes_existing_demos():
    task = L.AdaptationBenchmark().build_tasks()[1]
    eng = L.RuleInductionEngine()
    init = eng.induce([L.SymbolicExample(task.train_pool[0].inputs, task.train_pool[0].output)])
    failing = [e for e in task.train_pool if init.evaluate_fn(e.inputs) != e.output]
    assert len(failing) >= 2
    demos = [failing[0]]  # an already-included failing example
    res = eng.adapt_with_feedback(task, init, demos)
    assert res.corrections_applied == 1  # picked an unseen failing example, not demos[0]
    # no unseen failing example -> no correction
    all_failing = failing
    res0 = eng.adapt_with_feedback(task, init, all_failing)
    assert res0.corrections_applied == 0


def test_induce_recovers_each_family_exactly():
    rng = np.random.default_rng(77)
    cases = {
        "affine_mod": (5, 2, 4, 11),
        "bilinear_shift": (1, -2, 2, 3),
        "xor_affine_mod": (2, 3, 5, 13),
        "parity_gated": (3, -2, 1, 2),
        "quad_diff_mod": (3, 2, 4, 10),
    }
    for family, params in cases.items():
        pairs = [tuple(int(v) for v in rng.integers(0, 13, size=2)) for _ in range(12)]
        demos = make_examples(family, params, pairs)
        rule = L.RuleInductionEngine().induce(demos)
        assert rule.exact_match_train, family
        held = [(int(a), int(b)) for a, b in rng.integers(0, 13, size=(40, 2))]
        assert L.rule_accuracy(rule, make_examples(family, params, held)) >= 0.95, family


def test_induce_mdl_prefers_simpler_among_exact_matches():
    demos = [L.SymbolicExample((0, 0), 0)]
    rule = L.RuleInductionEngine().induce(demos)
    assert rule.exact_match_train
    assert rule.complexity == min(L._FAMILY_BASE_COMPLEXITY.values())  # all-zero params, simplest family


def test_induce_uses_only_demos_and_respects_allowed_families():
    pairs = [(1, 2), (3, 4), (5, 1), (2, 2), (6, 3), (0, 5)]
    demos = make_examples("quad_diff_mod", (2, 1, 3, 10), pairs)
    eng = L.RuleInductionEngine()
    unrestricted = eng.induce(demos)
    restricted = eng.induce(demos, allowed_families=["affine_mod"])
    assert restricted.family == "affine_mod"
    assert unrestricted.exact_match_train and not restricted.exact_match_train
    with pytest.raises(ValueError, match="unknown family"):
        eng.induce(demos, allowed_families=["nope"])
    with pytest.raises(ValueError, match="non-empty"):
        eng.induce(demos, allowed_families=[])


def test_induce_is_task_id_independent_and_deterministic():
    tasks = L.AdaptationBenchmark().build_tasks()
    t = tasks[1]
    a = L.RuleInductionEngine().induce(t.train_pool[:4])
    renamed = L.SymbolicRuleTask("zzz", "other", "", t.rule_fn, t.train_pool, t.test_examples, "x")
    b = L.RuleInductionEngine().induce(renamed.train_pool[:4])
    assert (a.expression, a.params) == (b.expression, b.params)
    src = (SUBSYSTEM_DIR / "learning.py").read_text()
    for task in tasks:
        assert f'"{task.task_id}"' not in src.split("_BENCH_SPECS")[0]
        assert f"== {task.task_id!r}" not in src


@pytest.mark.parametrize("bad", [[L.SymbolicExample((1,), 2)], [L.SymbolicExample((1, 2, 3), 2)],
                                 [L.SymbolicExample((1.5, 2), 2)], [L.SymbolicExample((1, 2), 2.5)]])
def test_induce_rejects_malformed_examples(bad):
    with pytest.raises(ValueError):
        L.RuleInductionEngine().induce(bad)


def test_benchmark_tasks_invented_disjoint_and_correct():
    tasks = L.AdaptationBenchmark().build_tasks()
    assert len(tasks) >= 5
    assert len({t.rule_family for t in tasks}) == 5
    for t in tasks:
        train = {e.inputs for e in t.train_pool}
        test = {e.inputs for e in t.test_examples}
        assert not train & test
        assert all(t.rule_fn(e.inputs) == e.output for e in t.train_pool + t.test_examples)
    again = L.AdaptationBenchmark().build_tasks()
    assert [e.inputs for e in again[0].train_pool] == [e.inputs for e in tasks[0].train_pool]


def test_feedback_adaptation_uses_heldout_and_improves():
    task = L.AdaptationBenchmark().build_tasks()[1]  # bilinear
    eng = L.RuleInductionEngine()
    demos = task.train_pool[:1]
    init = eng.induce(demos)
    res = eng.adapt_with_feedback(task, init, demos, family_hint="bilinear_shift")
    assert res.corrections_applied == 1
    assert res.initial_accuracy == L.rule_accuracy(init, task.test_examples)
    assert res.delta_after_feedback == pytest.approx(res.post_feedback_accuracy - res.initial_accuracy)
    assert res.delta_after_feedback > 0
    assert_et(res.evaluated_at_et)
    # explicit counterexample is honoured
    fb = task.train_pool[3]
    res2 = eng.adapt_with_feedback(task, init, demos, feedback_example=fb)
    assert res2.corrections_applied == 1
    with pytest.raises(ValueError, match="family_hint"):
        eng.adapt_with_feedback(task, init, demos, family_hint="bogus")


def test_feedback_no_failure_means_no_correction():
    task = L.AdaptationBenchmark().build_tasks()[0]
    eng = L.RuleInductionEngine()
    perfect = eng.induce(task.train_pool[:6])
    assert perfect.exact_match_train
    res = eng.adapt_with_feedback(task, perfect, task.train_pool[:6])
    if L.rule_accuracy(perfect, task.train_pool) == 1.0:
        assert res.corrections_applied == 0
        assert res.delta_after_feedback == 0.0


def test_adaptation_benchmark_report_shows_real_gain():
    rep = L.AdaptationBenchmark().run()
    assert rep.k_values == [0, 1, 2, 4]
    assert rep.mean_accuracy_by_k[0] < 0.2
    assert rep.mean_accuracy_by_k[4] > 0.95
    assert rep.monotonic_gain_0_to_max == pytest.approx(rep.mean_accuracy_by_k[4] - rep.mean_accuracy_by_k[0])
    assert rep.monotonic_gain_0_to_max > 0.7
    assert rep.mean_accuracy_by_k[4] >= rep.mean_accuracy_by_k[2] >= rep.mean_accuracy_by_k[0]
    assert len(rep.task_results) >= 5
    assert_et(rep.evaluated_at_et)
    json.dumps(rep.to_dict(), allow_nan=False)
    with pytest.raises(ValueError):
        L.AdaptationBenchmark().run(k_values=(0, 0))
    with pytest.raises(ValueError):
        L.AdaptationBenchmark().run(k_values=(0, 99))
    with pytest.raises(ValueError):
        L.AdaptationBenchmark(n_train=0)


# ===========================================================================
# abstraction
# ===========================================================================

ENGINE = A.AnalogyTransferEngine()
DET = A.IsomorphismDetector()


@pytest.fixture(scope="module")
def suite():
    return A.build_isomorphism_suite_15()


def test_suite_has_15_tasks_three_per_family(suite):
    assert len(suite) == 15
    assert len({t.task_id for t in suite}) == 15
    for cls in A.CANONICAL_CLASSES:
        assert sum(1 for t in suite if t.canonical_class == cls) == 3
    assert {c.value for c in A.CanonicalClass} == set(A.CANONICAL_CLASSES) and len(A.CANONICAL_CLASSES) == 5
    for t in suite:
        assert t.source.domain != t.target.domain


def test_suite_all_fifteen_pass_with_independent_verification():
    rep = A.run_isomorphism_suite_15()
    failures = [(t["task_id"], t["checks"], t["reason"]) for t in rep.per_task if not t["passed"]]
    assert not failures, failures
    assert rep.total == 15 and rep.passed == 15 and rep.all_passed
    assert all(v == 3 for v in rep.per_family_passed.values())
    assert_et(rep.evaluated_at_et)
    json.dumps(rep.to_dict(), allow_nan=False)


def test_suite_expected_values_match_independent_ground_truth(suite):
    expected = {t.task_id: t.expected_target_value for t in suite if t.expected_target_value is not None}
    assert len(expected) >= 8
    for t in suite:
        if t.expected_target_value is None:
            continue
        sol = ENGINE.solve(t.target)
        val = sol.get("cost", sol.get("value", sol.get("total_weight")))
        assert val == pytest.approx(t.expected_target_value)


def test_classification_uses_structure_not_domain_names(suite):
    for t in suite:
        for prob in (t.source, t.target):
            renamed = copy.deepcopy(prob)
            renamed.domain, renamed.title = "zzz", "qqq"
            assert A.classify_structure(renamed)[0] == t.canonical_class
            misleading = copy.deepcopy(prob)
            misleading.domain, misleading.title = "flow network matching sudoku", "shortest path"
            assert DET.extract_schema(misleading).canonical_class == t.canonical_class


def test_signature_invariant_under_entity_renaming():
    prob = A.make_dag("a", "d1", "t1", [("a", "b", 1), ("b", "c", 2), ("a", "c", 5)], "a", "c", "minimize")
    ren = {"a": "x1", "b": "x2", "c": "x3"}
    prob2 = A.make_dag("b", "other", "t2", [(ren[u], ren[v], w) for u, v, w in
                                            [("a", "b", 1), ("b", "c", 2), ("a", "c", 5)]], "x1", "x3", "minimize")
    s1, s2 = DET.extract_schema(prob), DET.extract_schema(prob2)
    assert s1.signature_hash == s2.signature_hash
    res = DET.detect(prob, prob2)
    assert res.isomorphic and res.identical_structure and res.structural_similarity == pytest.approx(1.0)
    assert res.symbol_map == ren


def test_schema_has_explicit_bindings_and_preconditions(suite):
    for t in suite:
        s = DET.extract_schema(t.source)
        roles = {b.role_type for b in s.bindings}
        assert {"variable", "objective"} <= roles
        assert s.preconditions == A.CLASS_PRECONDITIONS[t.canonical_class]
        assert 0.0 < s.confidence <= 1.0
        assert len(s.signature_hash) == 64
        assert_et(s.extracted_at_et)
        json.dumps(s.to_dict(), default=str)
    csp = DET.extract_schema(suite[0].source)
    assert any(b.role_type == "constraint" for b in csp.bindings)


def test_cross_class_pair_is_not_isomorphic(suite):
    by = {t.task_id: t for t in suite}
    res = DET.detect(by["dag-01"].source, by["flow-01"].source)
    assert not res.isomorphic and res.symbol_map == {}
    assert 0.0 <= res.structural_similarity <= 1.0
    sim_same = DET.detect(by["flow-01"].source, by["flow-01"].target).structural_similarity
    assert 0.0 <= sim_same <= 1.0
    assert_et(res.verified_at_et)


def test_unclassifiable_problem_rejected():
    junk = A.ProblemSpecification("j", "x", "y", ["a"], [], [], "none", {}, {})
    with pytest.raises(ValueError, match="no canonical class"):
        A.classify_structure(junk)
    tr = ENGINE.transfer(junk, {}, junk)
    assert not tr.transferred and tr.reason == "unclassifiable_structure"


# ---- preconditions (fail closed) -----------------------------------------


def test_precondition_dag_cycle_and_nonfinite_weight():
    cyc = A.make_dag("c", "d", "t", [("a", "b", 1), ("b", "c", 1), ("c", "a", 1)], "a", "c", "minimize")
    rep = ENGINE.check_preconditions(cyc)
    assert not rep.ok and "acyclic_graph_required" in rep.failed
    bad_w = A.make_dag("w", "d", "t", [("a", "b", float("nan")), ("b", "c", 1)], "a", "c", "minimize")
    assert "finite_weights_required" in ENGINE.check_preconditions(bad_w).failed
    inf_w = A.make_dag("w", "d", "t", [("a", "b", float("inf")), ("b", "c", 1)], "a", "c", "minimize")
    assert not ENGINE.check_preconditions(inf_w).ok
    with pytest.raises(ValueError, match="preconditions failed"):
        ENGINE.solve(cyc)


def test_precondition_flow_balance_and_capacity():
    unbalanced = A.make_flow("f", "d", "t", [("a", "b", 5)], balance={"a": -3, "b": 2})
    assert ENGINE.check_preconditions(unbalanced).failed == ["conservation_balance_required"]
    neg = A.make_flow("f", "d", "t", [("a", "b", -5)], balance={"a": -3, "b": 3})
    assert "non_negative_capacities_required" in ENGINE.check_preconditions(neg).failed
    ok = A.make_flow("f", "d", "t", [("a", "b", 5)], balance={"a": -3, "b": 3})
    assert ENGINE.check_preconditions(ok).ok


def test_precondition_csp_domains():
    empty = A.make_csp("c", "d", "t", {"x": [1, 2], "y": []}, [{"type": "not_equal", "vars": ["x", "y"]}])
    assert "non_empty_finite_domains_required" in ENGINE.check_preconditions(empty).failed
    nan_dom = A.make_csp("c", "d", "t", {"x": [1, float("inf")], "y": [1]}, [{"type": "not_equal", "vars": ["x", "y"]}])
    assert not ENGINE.check_preconditions(nan_dom).ok
    good = A.make_csp("c", "d", "t", {"x": [1, 2], "y": [1]}, [{"type": "not_equal", "vars": ["x", "y"]}])
    assert ENGINE.check_preconditions(good).ok


def test_precondition_bipartite_structure():
    ok = A.make_matching("m", "d", "t", ["a"], ["x"], [("a", "x", 1)], "maximize")
    assert ENGINE.check_preconditions(ok).ok
    intra = A.make_matching("m", "d", "t", ["a", "b"], ["x"], [("a", "b", 1), ("a", "x", 1)], "maximize")
    assert ENGINE.check_preconditions(intra).failed == ["bipartite_structure_required"]
    overlap = A.make_matching("m", "d", "t", ["a"], ["a"], [("a", "a", 1)], "maximize")
    assert not ENGINE.check_preconditions(overlap).ok


def test_precondition_monotone_operator():
    ok = A.make_fixed_point("f", "d", "t", ["a", "b"], ["a"], [(["a"], "b")])
    assert ENGINE.check_preconditions(ok).ok
    neg = copy.deepcopy(ok)
    neg.relations[0]["negated_premises"] = ["b"]
    assert ENGINE.check_preconditions(neg).failed == ["monotone_operator_required"]
    retract = copy.deepcopy(ok)
    retract.relations[0]["retracts"] = ["a"]
    assert not ENGINE.check_preconditions(retract).ok
    outside = A.make_fixed_point("f", "d", "t", ["a"], ["a"], [(["a"], "zzz")])
    assert not ENGINE.check_preconditions(outside).ok


# ---- solvers & verifiers ---------------------------------------------------


def test_csp_solver_found_solution_verifies_and_unsat_returns_none():
    p = A.make_csp("c", "d", "t", {"x": [1, 2, 3], "y": [1, 2, 3], "z": [1, 2, 3]},
                   [{"type": "all_different", "vars": ["x", "y", "z"]},
                    {"type": "binary", "vars": ["x", "y"], "allowed_pairs": [[1, 2], [2, 3]]},
                    {"type": "unary", "var": "z", "allowed": [1]}])
    sol = ENGINE.solve(p)
    assert sol["assignment"] == {"x": 2, "y": 3, "z": 1}
    assert ENGINE.verify(p, sol).valid
    unsat = A.make_csp("c", "d", "t", {"x": [1], "y": [1]}, [{"type": "not_equal", "vars": ["x", "y"]}])
    assert ENGINE.solve(unsat) is None


def test_csp_verifier_catches_every_violation_kind():
    p = A.make_csp("c", "d", "t", {"x": [1, 2], "y": [1, 2], "z": [1, 2]},
                   [{"type": "not_equal", "vars": ["x", "y"], "id": "ne"},
                    {"type": "capacity", "vars": ["x", "y", "z"], "limit": 2, "id": "cap"},
                    {"type": "unary", "var": "z", "allowed": [2], "id": "un"}])
    assert ENGINE.verify(p, {"assignment": {"x": 1, "y": 2, "z": 2}}).valid
    assert "constraint_violation:ne" in ENGINE.verify(p, {"assignment": {"x": 1, "y": 1, "z": 2}}).reasons
    assert "constraint_violation:cap" in ENGINE.verify(p, {"assignment": {"x": 2, "y": 2, "z": 2}}).reasons
    assert "constraint_violation:un" in ENGINE.verify(p, {"assignment": {"x": 1, "y": 2, "z": 1}}).reasons
    assert "domain_violation:x" in ENGINE.verify(p, {"assignment": {"x": 9, "y": 2, "z": 2}}).reasons
    assert not ENGINE.verify(p, {"assignment": {"x": 1}}).valid
    assert not ENGINE.verify(p, {}).valid


def test_dag_min_and_max_and_verifier_rejects_wrong_paths():
    edges = [("s", "a", 1), ("s", "b", 4), ("a", "b", 2), ("a", "t", 7), ("b", "t", 1)]
    lo = A.make_dag("d", "x", "t", edges, "s", "t", "minimize")
    hi = A.make_dag("d", "x", "t", edges, "s", "t", "maximize")
    s_lo, s_hi = ENGINE.solve(lo), ENGINE.solve(hi)
    assert (s_lo["path"], s_lo["cost"]) == (["s", "a", "b", "t"], 4)
    assert (s_hi["path"], s_hi["cost"]) == (["s", "a", "t"], 8)
    assert ENGINE.verify(lo, s_lo).valid and ENGINE.verify(hi, s_hi).valid
    assert "path_not_optimal" in ENGINE.verify(lo, {"path": ["s", "b", "t"], "cost": 5}).reasons
    assert "cost_mismatch" in ENGINE.verify(lo, {"path": ["s", "a", "b", "t"], "cost": 3}).reasons
    assert any(r.startswith("missing_edge") for r in ENGINE.verify(lo, {"path": ["s", "t"], "cost": 1}).reasons)
    assert "path_endpoints_invalid" in ENGINE.verify(lo, {"path": ["a", "t"], "cost": 7}).reasons
    assert "path_not_optimal" in ENGINE.verify(hi, s_lo).reasons
    unreachable = A.make_dag("d", "x", "t", [("s", "a", 1), ("b", "t", 1)], "s", "t", "minimize")
    assert ENGINE.solve(unreachable) is None


def test_flow_feasible_and_maxflow_with_kirchhoff_verifier():
    p = A.make_flow("f", "d", "t", [("a", "m", 4), ("m", "b", 4), ("a", "b", 1)], balance={"a": -5, "m": 0, "b": 5})
    sol = ENGINE.solve(p)
    assert sol["flows"] == [4, 4, 1]
    assert ENGINE.verify(p, sol).valid
    assert "kirchhoff_violation:m" in ENGINE.verify(p, {"flows": [4, 3, 1], "value": 5}).reasons
    assert "capacity_exceeded" in ENGINE.verify(p, {"flows": [5, 5, 0], "value": 5}).reasons
    assert "negative_flow" in ENGINE.verify(p, {"flows": [-1, -1, 7], "value": 5}).reasons
    infeasible = A.make_flow("f", "d", "t", [("a", "b", 1)], balance={"a": -3, "b": 3})
    assert ENGINE.solve(infeasible) is None
    mf = A.make_flow("f", "d", "t", [("s", "a", 3), ("s", "b", 2), ("a", "t", 2), ("b", "t", 3), ("a", "b", 1)],
                     source="s", target="t", objective="max_flow")
    ms = ENGINE.solve(mf)
    assert ms["value"] == 5 and ENGINE.verify(mf, ms).valid
    sub = {"flows": [2, 2, 2, 2, 0], "value": 4}
    assert "flow_not_maximum" in ENGINE.verify(mf, sub).reasons


def _maxflow_problem():
    return A.make_flow("f", "d", "t", [("s", "a", 3), ("s", "b", 2), ("a", "t", 2), ("b", "t", 3), ("a", "b", 1)],
                       source="s", target="t", objective="max_flow")


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), float("-inf"), True, False, "5", [5]])
def test_flow_verifier_rejects_missing_or_malformed_value_max_flow(value):
    """NaN comparisons are always False: a missing/NaN value must not fail open."""
    p = _maxflow_problem()
    good = ENGINE.solve(p)
    assert ENGINE.verify(p, good).valid
    bad = {"flows": list(good["flows"])}
    if value is not None:
        bad["value"] = value
    res = ENGINE.verify(p, bad)
    assert not res.valid
    assert res.reasons == ["flow_value_missing_or_malformed"]
    assert ENGINE.verify(p, bad, A._FLOW).valid is False
    # a wrong-but-finite value is still a plain mismatch
    assert "flow_value_mismatch" in ENGINE.verify(p, {"flows": good["flows"], "value": good["value"] + 1}).reasons


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_flow_verifier_rejects_malformed_value_feasible_flow(value):
    p = A.make_flow("f", "d", "t", [("a", "m", 4), ("m", "b", 4), ("a", "b", 1)], balance={"a": -5, "m": 0, "b": 5})
    good = ENGINE.solve(p)
    assert ENGINE.verify(p, good).valid
    assert ENGINE.verify(p, {"flows": good["flows"]}).valid  # value optional for feasible flow
    assert ENGINE.verify(p, {"flows": good["flows"], "value": value}).reasons == ["flow_value_missing_or_malformed"]
    assert "flow_value_mismatch" in ENGINE.verify(p, {"flows": good["flows"], "value": 4}).reasons


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, None, "x"])
def test_flow_verifier_rejects_malformed_flow_entries(bad):
    p = _maxflow_problem()
    good = ENGINE.solve(p)
    flows = list(good["flows"])
    flows[0] = bad
    assert ENGINE.verify(p, {"flows": flows, "value": good["value"]}).reasons == ["flows_malformed"]


@pytest.mark.parametrize("cost", [None, float("nan"), float("inf"), True])
def test_dag_verifier_rejects_missing_nan_or_bool_cost(cost):
    p = A.make_dag("d", "x", "t", [("s", "a", 1), ("a", "t", 2), ("s", "t", 5)], "s", "t", "minimize")
    good = ENGINE.solve(p)
    assert ENGINE.verify(p, good).valid
    bad = {"path": good["path"]}
    if cost is not None:
        bad["cost"] = cost
    res = ENGINE.verify(p, bad)
    assert not res.valid and res.reasons == ["path_or_cost_missing"]
    assert not ENGINE.verify(p, {"cost": good["cost"]}).valid  # missing path


@pytest.mark.parametrize("total", [None, float("nan"), float("inf"), True])
def test_matching_verifier_rejects_missing_nan_or_bool_total(total):
    p = A.make_matching("m", "d", "t", ["a", "b"], ["x", "y"],
                        [("a", "x", 10), ("a", "y", 9), ("b", "x", 9), ("b", "y", 1)], "maximize")
    good = ENGINE.solve(p)
    assert ENGINE.verify(p, good).valid
    bad = {"pairs": good["pairs"]}
    if total is not None:
        bad["total_weight"] = total
    res = ENGINE.verify(p, bad)
    assert not res.valid and res.reasons == ["pairs_malformed"]


def test_nonfinite_problem_data_never_verifies():
    """Non-finite capacities / weights are rejected by preconditions, so no verifier compares against NaN."""
    nan = float("nan")
    fl = A.make_flow("f", "d", "t", [("s", "t", nan)], source="s", target="t", objective="max_flow")
    assert not ENGINE.verify(fl, {"flows": [0], "value": 0}).valid
    dag = A.make_dag("d", "x", "t", [("s", "t", nan)], "s", "t", "minimize")
    assert not ENGINE.verify(dag, {"path": ["s", "t"], "cost": nan}).valid
    mt = A.make_matching("m", "d", "t", ["a"], ["x"], [("a", "x", nan)], "maximize")
    assert not ENGINE.verify(mt, {"pairs": [["a", "x"]], "total_weight": nan}).valid


def test_edmonds_karp_is_named_accurately_and_solves_flow():
    assert hasattr(A.AnalogyTransferEngine, "_edmonds_karp")
    assert not hasattr(A.AnalogyTransferEngine, "_dinic_like")
    value, flows = A.AnalogyTransferEngine._edmonds_karp(4, [(0, 1, 3), (0, 2, 2), (1, 3, 2), (2, 3, 3), (1, 2, 1)], 0, 3)
    assert value == 5 and len(flows) == 5


def test_csp_wellformed_rejects_duplicate_entities():
    cons = [{"type": "not_equal", "vars": ["x", "y"]}]
    ok = A.make_csp("c", "d", "t", {"x": [1, 2], "y": [1]}, cons)
    assert A._csp_wellformed(ok) and ENGINE.check_preconditions(ok).ok
    dup = A.make_csp("c", "d", "t", {"x": [1, 2], "y": [1]}, cons)
    dup.entities = ["x", "y", "x"]
    assert not A._csp_wellformed(dup)
    rep = ENGINE.check_preconditions(dup, A._CSP)
    assert not rep.ok and "well_formed_constraints_required" in rep.failed
    res = ENGINE.verify(dup, {"assignment": {"x": 2, "y": 1}}, A._CSP)
    assert not res.valid and "precondition:well_formed_constraints_required" in res.reasons
    with pytest.raises(ValueError):
        ENGINE.solve(dup, A._CSP)


def test_matching_optimal_vs_greedy_and_verifier():
    edges = [("a", "x", 10), ("a", "y", 9), ("b", "x", 9), ("b", "y", 1)]
    p = A.make_matching("m", "d", "t", ["a", "b"], ["x", "y"], edges, "maximize")
    sol = ENGINE.solve(p)
    assert sol["total_weight"] == 18 and sol["pairs"] == [["a", "y"], ["b", "x"]]  # greedy would give 11
    assert ENGINE.verify(p, sol).valid
    assert "matching_not_optimal" in ENGINE.verify(p, {"pairs": [["a", "x"], ["b", "y"]], "total_weight": 11}).reasons
    assert "not_one_to_one" in ENGINE.verify(p, {"pairs": [["a", "x"], ["b", "x"]], "total_weight": 19}).reasons
    assert "weight_mismatch" in ENGINE.verify(p, {"pairs": [["a", "y"], ["b", "x"]], "total_weight": 20}).reasons
    assert ENGINE.verify(p, {"pairs": [["a", "z"]], "total_weight": 1}).reasons == ["partition_violation"]
    mn = A.make_matching("m", "d", "t", ["a", "b"], ["x", "y"], edges, "minimize")
    assert ENGINE.solve(mn)["total_weight"] == min(10 + 1, 9 + 9)
    infeasible = A.make_matching("m", "d", "t", ["a", "b"], ["x"], [("a", "x", 1)], "minimize")
    sol_inf = ENGINE.solve(infeasible)
    assert sol_inf["total_weight"] == 1 and len(sol_inf["pairs"]) == 1


def test_fixed_point_least_closure_and_minimality_check():
    p = A.make_fixed_point("f", "d", "t", list("abcde"), ["a"], [(["a"], "b"), (["b", "c"], "d"), (["b"], "e")])
    sol = ENGINE.solve(p)
    assert sol["closure"] == ["a", "b", "e"]
    assert ENGINE.verify(p, sol).valid
    assert "closure_not_minimal" in ENGINE.verify(p, {"closure": ["a", "b", "c", "e"]}).reasons
    assert "not_closed_under_rules" in ENGINE.verify(p, {"closure": ["a", "b"]}).reasons
    assert "seed_not_contained" in ENGINE.verify(p, {"closure": ["b", "e"]}).reasons
    assert ENGINE.verify(p, {"closure": ["a", "zzz"]}).reasons == ["closure_outside_universe"]
    empty_premise = A.make_fixed_point("f", "d", "t", ["a", "b"], [], [([], "a"), (["a"], "b")])
    assert ENGINE.solve(empty_premise)["closure"] == ["a", "b"]
    assert ENGINE.verify(empty_premise, {"closure": ["a", "b"]}).valid


# ---- transfer ---------------------------------------------------------------


def test_transfer_success_matches_target_solution(suite):
    t = next(x for x in suite if x.task_id == "dag-02")
    res = ENGINE.transfer(t.source, t.source_solution, t.target)
    assert res.transferred and res.target_verified and res.source_verified and res.class_match
    assert res.target_solution["cost"] == 19
    assert res.target_solution["path"][0] == "ingest" and res.target_solution["path"][-1] == "publish"
    assert res.symbol_map and res.reason == "ok"
    assert_et(res.verified_at_et)


def test_transfer_fail_closed_paths(suite):
    by = {t.task_id: t for t in suite}
    dag, flow = by["dag-01"], by["flow-01"]
    # bad source solution
    bad = ENGINE.transfer(dag.source, {"path": ["fetch", "link"], "cost": 1}, dag.target)
    assert not bad.transferred and bad.reason == "source_solution_failed_verification" and bad.target_solution is None
    # class mismatch
    mism = ENGINE.transfer(dag.source, dag.source_solution, flow.target)
    assert not mism.transferred and mism.reason == "canonical_class_mismatch" and not mism.class_match
    # target precondition failure (cycle)
    cyc = A.make_dag("cyc", "x", "t", [("kickoff", "a", 1), ("a", "kickoff", 1), ("a", "release", 1)],
                     "kickoff", "release", "maximize")
    pre = ENGINE.transfer(dag.source, dag.source_solution, cyc)
    assert not pre.transferred and pre.target_solution is None
    assert pre.failed_preconditions and "acyclic_graph_required" in pre.failed_preconditions
    assert not pre.preconditions_ok
    # unbalanced flow target
    unbal = A.make_flow("u", "x", "t", [("a", "b", 3)], balance={"a": -3, "b": 1})
    fl = ENGINE.transfer(flow.source, flow.source_solution, unbal)
    assert not fl.transferred and "conservation_balance_required" in fl.failed_preconditions
    # infeasible but well-formed target
    inf = A.make_flow("i", "x", "t", [("a", "b", 1)], balance={"a": -3, "b": 3})
    r = ENGINE.transfer(flow.source, flow.source_solution, inf)
    assert not r.transferred and r.reason == "target_infeasible"


# ===========================================================================
# creativity
# ===========================================================================


def cand(cid="c", comps=("a", "b"), params=None, relaxed=(), emb=None, stype="composition"):
    return CC(cid, stype, comps, params or {"k": 1}, relaxed, emb)


CC = C.CreativeCandidate
ok_verifier = lambda c: (True, 1.0)
const = lambda v: (lambda c: v)


def test_canonical_signature_ignores_id_and_order_of_relaxations():
    a = CC("id1", "t", ("x", "y"), {"p": 1, "q": 2}, ("r1", "r2"), description="one")
    b = CC("id2", "t", ["x", "y"], {"q": 2, "p": 1}, ("r2", "r1"), embedding=[1.0, 0.0], description="two")
    assert a.canonical_signature() == b.canonical_signature()
    assert a.canonical_signature() != CC("id1", "t", ("y", "x"), {"p": 1, "q": 2}, ("r1", "r2")).canonical_signature()
    assert a.canonical_signature() != CC("id1", "t", ("x", "y"), {"p": 1, "q": 3}, ("r1", "r2")).canonical_signature()
    assert a.canonical_signature() != CC("id1", "t2", ("x", "y"), {"p": 1, "q": 2}, ("r1", "r2")).canonical_signature()


def test_candidate_rejects_bad_embedding():
    for bad in ([float("nan"), 1.0], [], [[1.0]]):
        with pytest.raises(ValueError):
            CC("c", "t", ("a",), {}, (), embedding=bad)


def test_verifier_gate_zeroes_all_axes_even_if_novel_and_useful():
    c = cand(comps=("wild", "new"))
    for verdict in ((False, 1.0), (True, 0.0), (True, -0.5), (True, float("nan"))):
        m = C.evaluate_creative_candidate(c, [], lambda _c, v=verdict: v, const(100.0), 0.0, const(1.0))
        assert m.verified is False and m.correctness == 0.0
        assert m.utility == 0.0 and m.generalization == 0.0 and m.composite_score == 0.0
        assert m.rejection_reason == "failed_independent_verifier"
        assert m.novelty == 1.0  # novelty reported but never rewarded
    def boom(_c):
        raise RuntimeError("verifier crashed")
    m = C.evaluate_creative_candidate(c, [], boom, const(100.0), 0.0, const(1.0))
    assert not m.verified and m.composite_score == 0.0


def test_verified_candidate_axes_bounded_and_composite_positive():
    arch = [cand("a0", ("a",), {"k": 1})]
    peers = [cand("p0", ("z", "q"), {"k": 9})]
    c = cand("n", ("x", "y"), {"k": 5}, relaxed=("r",))
    m = C.evaluate_creative_candidate(c, arch, lambda _c: (True, 0.9), const(3.0), 1.0, const(0.6), peers)
    for axis in ("novelty", "correctness", "utility", "generalization", "diversity", "composite_score"):
        assert 0.0 <= getattr(m, axis) <= 1.0, axis
    assert m.verified and m.rejection_reason is None
    assert m.correctness == pytest.approx(0.9)
    assert m.generalization == pytest.approx(0.6)
    assert m.utility == pytest.approx(2.0 / 3.0)  # gain 2 / (2 + scale 1)
    assert m.composite_score > 0
    assert_et(m.evaluated_at_et)
    json.dumps(m.to_dict(), allow_nan=False)


def test_novelty_empty_duplicate_and_graded():
    c = cand("n", ("a", "b"), {"k": 1})
    assert C.novelty_score(c, []) == 1.0
    dup = CC("other-id", "composition", ("a", "b"), {"k": 1}, ())
    assert C.novelty_score(c, [dup]) == 0.0
    near = cand("near", ("a", "b"), {"k": 2})
    far = cand("far", ("x", "y", "z"), {"j": 7}, relaxed=("r",), stype="other")
    n_near, n_far = C.novelty_score(c, [near]), C.novelty_score(c, [far])
    assert 0.0 < n_near < n_far <= 1.0
    # nearest archive member decides
    assert C.novelty_score(c, [near, far]) == pytest.approx(n_near)


def test_novelty_uses_embedding_cosine_distance():
    base = cand("b", ("a",), {"k": 1}, emb=[1.0, 0.0])
    same_dir = cand("s", ("a",), {"k": 2}, emb=[2.0, 0.0])
    opposite = cand("o", ("a",), {"k": 2}, emb=[-1.0, 0.0])
    assert C.novelty_score(opposite, [base]) > C.novelty_score(same_dir, [base])
    with pytest.raises(ValueError, match="dimension"):
        C.novelty_score(cand("m", ("a",), {"k": 2}, emb=[1.0, 0.0, 0.0]), [base])


def test_utility_requires_positive_gain_over_baseline():
    c = cand()
    for score in (1.0, 0.5, -3.0):
        m = C.evaluate_creative_candidate(c, [], ok_verifier, const(score), 1.0, const(0.5))
        assert m.utility == 0.0
    hi = C.evaluate_creative_candidate(c, [], ok_verifier, const(5.0), 1.0, const(0.5))
    lo = C.evaluate_creative_candidate(c, [], ok_verifier, const(2.0), 1.0, const(0.5))
    assert 0 < lo.utility < hi.utility < 1.0
    big = C.evaluate_creative_candidate(c, [], ok_verifier, const(5.0), 1.0, const(0.5), utility_scale=100.0)
    assert big.utility < hi.utility


def test_generalization_clipped_and_inputs_validated():
    c = cand()
    assert C.evaluate_creative_candidate(c, [], ok_verifier, const(2.0), 0.0, const(7.0)).generalization == 1.0
    assert C.evaluate_creative_candidate(c, [], ok_verifier, const(2.0), 0.0, const(-2.0)).generalization == 0.0
    with pytest.raises(ValueError):
        C.evaluate_creative_candidate(c, [], ok_verifier, const(2.0), float("nan"), const(1.0))
    with pytest.raises(ValueError):
        C.evaluate_creative_candidate(c, [], ok_verifier, const(2.0), 0.0, const(1.0), utility_scale=0.0)
    with pytest.raises(ValueError):
        C.evaluate_creative_candidate(c, [], ok_verifier, const(float("inf")), 0.0, const(1.0))
    with pytest.raises(ValueError):
        C.evaluate_creative_candidate(c, [], ok_verifier, const(2.0), 0.0, const(float("nan")))


def test_diversity_mean_pairwise_distance_to_archive_and_peers():
    c = cand("c", ("a",), {"k": 1})
    assert C.diversity_score(c, []) == 1.0
    p1, p2 = cand("p1", ("x",), {"k": 2}), cand("p2", ("y", "z"), {"j": 3})
    d = C.diversity_score(c, [p1], [p2])
    assert d == pytest.approx((C.structural_distance(c, p1) + C.structural_distance(c, p2)) / 2)
    twin = CC("twin", "composition", ("a",), {"k": 1}, ())
    assert C.diversity_score(c, [twin]) == 0.0
    assert C.structural_distance(c, p1) == C.structural_distance(p1, c)


def _ev(cid, nov, util, gen, div, verified=True, corr=1.0):
    m = C.CreativityMetrics(cid, nov, corr if verified else 0.0, util, gen, div, verified, 0.5,
                            None if verified else C.REJECT_UNVERIFIED, C.et_now_iso())
    return C.EvaluatedCandidate(cand(cid, (cid,), {"id": cid}), m)


def test_pareto_frontier_exact_and_excludes_unverified():
    eng = C.InventionEngine()
    a = _ev("a", 0.9, 0.1, 0.5, 0.5)
    b = _ev("b", 0.1, 0.9, 0.5, 0.5)
    dominated = _ev("c", 0.05, 0.05, 0.4, 0.4)
    cheat = _ev("cheat", 1.0, 1.0, 1.0, 1.0, verified=False)  # dominates everything on paper
    zero_corr = _ev("zc", 1.0, 1.0, 1.0, 1.0, verified=True, corr=0.0)
    front = eng.pareto_frontier_discoveries([a, b, dominated, cheat, zero_corr])
    assert {e.candidate.candidate_id for e in front} == {"a", "b"}
    # brute-force check on a random population
    rng = np.random.default_rng(3)
    pop = [_ev(f"r{i}", *[float(x) for x in rng.random(4)]) for i in range(40)]
    got = {e.candidate.candidate_id for e in eng.pareto_frontier_discoveries(pop)}
    vec = {e.candidate.candidate_id: tuple(getattr(e.metrics, k) for k in C.PARETO_AXES) for e in pop}
    dom = lambda x, y: all(p >= q for p, q in zip(x, y)) and any(p > q for p, q in zip(x, y))
    brute = {i for i in vec if not any(dom(vec[j], vec[i]) for j in vec if j != i)}
    assert got == brute
    with pytest.raises(ValueError):
        eng.pareto_frontier_discoveries([a], axes=("bogus",))
    assert eng.pareto_frontier_discoveries([cheat]) == []


def test_promote_applies_thresholds_and_archives_only_promoted():
    eng = C.InventionEngine()
    good = _ev("good", 0.8, 0.6, 0.4, 0.5)
    low_util = _ev("lu", 0.9, 0.01, 0.4, 0.9)
    low_nov = _ev("ln", 0.05, 0.9, 0.9, 0.1)
    partial = _ev("part", 0.99, 0.99, 0.99, 0.99, corr=0.5)
    cheat = _ev("cheat", 1.0, 1.0, 1.0, 1.0, verified=False)
    promoted = eng.promote_discoveries([good, low_util, low_nov, cheat])
    ids = {e.candidate.candidate_id for e in promoted}
    assert ids == {"good"}  # cheat unverified; lu/ln fail utility/novelty floors
    assert all(e.metrics.correctness >= 1.0 and e.metrics.utility >= 0.05 and e.metrics.novelty >= 0.1 for e in promoted)
    assert [c.candidate_id for c in eng.archive] == [e.candidate.candidate_id for e in promoted]
    # Pareto-first: a verified-but-partial candidate that dominates `good` blocks it, and fails correctness itself
    assert C.InventionEngine().promote_discoveries([good, partial]) == []
    assert C.InventionEngine().promote_discoveries([partial], min_correctness=0.5) == [partial]
    # raising generalization threshold removes good
    eng2 = C.InventionEngine()
    assert eng2.promote_discoveries([good], min_generalization=0.9) == []
    assert eng2.archive == []
    # re-promoting the same structure does not duplicate the archive
    assert eng.promote_discoveries(promoted) == []


def test_generate_candidates_deterministic_unique_and_dedup_against_archive():
    prims = [C.PrimitiveStrategy(n, "cat", {n + "_p": i}) for i, n in enumerate(["p0", "p1", "p2", "p3"])]
    rels = [C.ConstraintRelaxation("r0", "tol", 3), C.ConstraintRelaxation("r1", "order", False)]
    seed = cand("seed", ("p0",), {"p0_p": 0, "depth": 4})
    eng = C.InventionEngine()
    eng.add_to_archive(seed)
    a = eng.generate_candidates([seed], prims, rels, max_candidates=20, rng_seed=7)
    b = C.InventionEngine()
    b.add_to_archive(seed)
    b = b.generate_candidates([seed], prims, rels, max_candidates=20, rng_seed=7)
    assert [c.canonical_signature() for c in a] == [c.canonical_signature() for c in b]
    sigs = [c.canonical_signature() for c in a]
    assert len(sigs) == len(set(sigs)) == 20
    assert seed.canonical_signature() not in sigs
    assert len({c.candidate_id for c in a}) == 20
    other = eng.generate_candidates([seed], prims, rels, max_candidates=20, rng_seed=8)
    assert [c.canonical_signature() for c in other] != sigs
    # candidates now in archive are never re-generated
    for c in a:
        eng.add_to_archive(c)
    again = eng.generate_candidates([seed], prims, rels, max_candidates=20, rng_seed=7)
    assert not {c.canonical_signature() for c in again} & set(sigs)
    assert any(c.relaxed_constraints for c in a)
    assert any(len(c.components) >= 2 for c in a)
    assert eng.generate_candidates([], [], [], max_candidates=5) == []
    with pytest.raises(ValueError):
        eng.generate_candidates([seed], prims, rels, max_candidates=-1)


def _cycle_setup():
    prims = [C.PrimitiveStrategy("sort", "o", {"depth": 2}), C.PrimitiveStrategy("hash", "i", {"b": 8}),
             C.PrimitiveStrategy("prune", "f", {"t": 4}), C.PrimitiveStrategy("cache", "m", {"s": 16})]
    rels = [C.ConstraintRelaxation("approx", "tol", 2), C.ConstraintRelaxation("reorder", "ordered", False)]
    seed = cand("seed", ("sort",), {"depth": 2})
    return prims, rels, seed


def test_invention_cycle_rejects_wrong_candidates_and_promotes_only_verified():
    prims, rels, seed = _cycle_setup()
    eng = C.InventionEngine()
    eng.add_to_archive(seed)
    # independent ground truth: wrong if a relaxation drops the ordering requirement
    verifier = lambda c: (False, 0.0) if c.parameters.get("ordered") is False else (True, 1.0)
    utility = lambda c: 0.3 * len(c.components) + 0.1 * len(c.relaxed_constraints)
    gen = lambda c: min(1.0, 0.2 * len(c.components))
    rep, ev = eng.run_invention_cycle([seed], prims, rels, verifier, utility, 0.3, gen, max_candidates=24, rng_seed=11)
    assert rep.generated_count == rep.evaluated_count == len(ev) == 24
    assert rep.deduplicated_count == 24
    assert rep.verified_count + rep.rejected_incorrect_count == 24
    assert rep.rejected_incorrect_count > 0 and rep.verified_count > 0
    by_id = {e.candidate.candidate_id: e for e in ev}
    for e in ev:
        if e.candidate.parameters.get("ordered") is False:
            assert not e.metrics.verified and e.metrics.composite_score == 0.0
    assert rep.promoted_ids and set(rep.promoted_ids) <= set(by_id)
    for cid in rep.promoted_ids:
        m = by_id[cid].metrics
        assert m.verified and m.correctness >= 1.0 and by_id[cid].candidate.parameters.get("ordered") is not False
    assert rep.archive_size == 1 + len(rep.promoted_ids) == len(eng.archive)
    assert rep.pareto_count >= len(rep.promoted_ids)
    assert_et(rep.evaluated_at_et)
    json.dumps(rep.to_dict(), allow_nan=False)
    # second cycle with a different seed yields new candidates only
    rep2, ev2 = eng.run_invention_cycle([seed], prims, rels, verifier, utility, 0.3, gen, max_candidates=10, rng_seed=12)
    first_sigs = {e.candidate.canonical_signature() for e in ev}
    archived = {c.canonical_signature() for c in eng.archive}
    assert archived >= {e.candidate.canonical_signature() for e in ev2 if e.candidate.candidate_id in rep2.promoted_ids}
    assert rep2.generated_count <= 10 and first_sigs


def test_all_wrong_cycle_promotes_nothing():
    prims, rels, seed = _cycle_setup()
    eng = C.InventionEngine()
    rep, ev = eng.run_invention_cycle([seed], prims, rels, lambda c: (False, 0.0), const(99.0), 0.0, const(1.0),
                                      max_candidates=12)
    assert rep.verified_count == 0 and rep.rejected_incorrect_count == 12
    assert rep.pareto_count == 0 and rep.promoted_ids == [] and eng.archive == []


# ===========================================================================
# cross-cutting: timestamps, JSON, standalone import
# ===========================================================================


@pytest.mark.parametrize("mod", [L, A, C])
def test_et_now_iso_is_eastern(mod):
    assert_et(mod.et_now_iso())
    assert mod.ET_ZONE.key == "America/New_York"


@pytest.mark.parametrize("mod", [L, A, C])
def test_source_has_no_utc_timestamps(mod):
    src = Path(mod.__file__).read_text()
    forbidden = [r"timezone\.utc", r"utcnow", r"[\"']Z[\"']", r"\bUTC\b", r"18307", r"cere-t4", r"axon_tools_perf_baseline"]
    for pat in forbidden:
        assert not re.search(pat, src), pat
    assert not re.search(r"\bO\d+\b", src)


@pytest.mark.parametrize("mod", [L, A, C])
def test_standalone_lazy_spine_import(mod):
    importlib.reload(mod)
    spine_file = SUBSYSTEM_DIR / "spine.py"
    assert mod.spine_available() == (mod._spine is not None)
    if not spine_file.exists():
        assert mod._spine is None
    assert "try:" in Path(mod.__file__).read_text() and "from . import spine as _spine" in Path(mod.__file__).read_text()


def test_build_subsystem_reports_are_json_safe_and_et_only():
    reports = [L.build_subsystem_report(), A.build_subsystem_report(), C.build_subsystem_report()]
    assert [r["subsystem"] for r in reports] == ["cere/learning", "cere/abstraction", "cere/creativity"]
    for r in reports:
        text = json.dumps(r, allow_nan=False)
        assert_et(r["generated_at_et"])
        assert not re.search(r"\d{2}:\d{2}:\d{2}(Z|\+00:00)", text)
        assert r["schema_version"] == 1
    assert reports[0]["function_vector"]["top_heads"][0]["layer"] == 1
    assert reports[1]["body"]["all_passed"] is True
    assert reports[2]["body"]["rejected_incorrect_count"] >= 0


def test_to_spine_payload_wraps_reports():
    rep = L.AdaptationBenchmark().run()
    payload = L.to_spine_payload(rep)
    assert payload["subsystem"] == "cere/learning" and payload["kind"] == "AdaptationBenchmarkReport"
    json.dumps(payload, allow_nan=False)
    payload_a = A.to_spine_payload(A.run_isomorphism_suite_15())
    assert payload_a["body"]["total"] == 15
