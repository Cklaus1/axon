"""Tests for CERE Division 5A engineering-core subsystems #19-#23.

Real numpy math throughout (SVD, TIES, DARE, cosine, sign-conflict), real DAG and
binary-search logic.  Standalone: relies only on PEP 420 namespace packages.
"""

from __future__ import annotations

import importlib
import json
import math
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

# Make the repo root importable under a bare ``pytest`` invocation (no conftest/pyproject here).
_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.cere_intelligence.subsystems import dependencies as dep
from tools.cere_intelligence.subsystems import fusion as fus
from tools.cere_intelligence.subsystems import interference as itf
from tools.cere_intelligence.subsystems import minimality as mn
from tools.cere_intelligence.subsystems import reconstruct as rec

ET_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} E[SD]T$")
MODULES = ("reconstruct", "fusion", "interference", "dependencies", "minimality")


# =========================================================================== #
# #19 reconstruct
# =========================================================================== #
def _matrix(seed=0, shape=(12, 9)):
    return np.random.default_rng(seed).normal(size=shape)


@pytest.mark.parametrize("r", [1, 3, 5, 9])
def test_svd_eckart_young_exact_frobenius_bound(r):
    w = _matrix()
    res = rec.svd_low_rank_reconstruct(w, rank=r)
    s = np.linalg.svd(w, compute_uv=False)
    expected = math.sqrt(float(np.sum(s[r:] ** 2)))
    assert res.frobenius_error == pytest.approx(expected, abs=1e-9)
    assert res.theoretical_tail_error == pytest.approx(expected, abs=1e-12)
    assert np.linalg.norm(w - res.reconstructed_matrix) == pytest.approx(expected, abs=1e-9)
    assert res.rank == r


def test_svd_full_rank_is_lossless_and_param_accounting():
    w = _matrix(1, (6, 4))
    res = rec.svd_low_rank_reconstruct(w, rank=4)
    assert np.allclose(res.reconstructed_matrix, w)
    assert res.spectral_energy_retained == pytest.approx(1.0)
    assert res.original_params == 24
    assert res.reconstructed_params == 4 * (6 + 4)
    assert res.compression_ratio == pytest.approx(24 / 40)
    assert np.allclose((res.u_factor * res.s_values) @ res.vt_factor, w)


def test_svd_spectral_energy_formula_and_relative_error():
    w = _matrix(2)
    res = rec.svd_low_rank_reconstruct(w, rank=2)
    s = np.linalg.svd(w, compute_uv=False)
    assert res.spectral_energy_retained == pytest.approx(np.sum(s[:2] ** 2) / np.sum(s**2))
    assert res.relative_frobenius_error == pytest.approx(
        np.linalg.norm(w - res.reconstructed_matrix) / np.linalg.norm(w)
    )


def test_svd_energy_rank_selection_is_minimal():
    w = np.diag([10.0, 5.0, 1.0, 0.1])
    energy = np.array([100, 25, 1, 0.01])
    cum = np.cumsum(energy) / energy.sum()
    res = rec.svd_low_rank_reconstruct(w, min_energy_retention=0.97)
    assert res.rank == int(np.argmax(cum >= 0.97)) + 1 == 2
    assert res.spectral_energy_retained >= 0.97
    # one rank less would miss the target
    assert cum[res.rank - 2] < 0.97
    assert rec.svd_low_rank_reconstruct(w, min_energy_retention=1.0).rank == 4


def test_svd_zero_matrix_is_fully_retained():
    res = rec.svd_low_rank_reconstruct(np.zeros((3, 5)), min_energy_retention=0.9)
    assert res.rank == 1
    assert res.spectral_energy_retained == 1.0
    assert res.frobenius_error == 0.0 and res.relative_frobenius_error == 0.0
    res2 = rec.svd_low_rank_reconstruct(np.zeros((3, 5)), rank=2)
    assert res2.spectral_energy_retained == 1.0


@pytest.mark.parametrize(
    "bad",
    [np.zeros(5), np.zeros((2, 2, 2)), np.zeros((0, 3)), np.array([[1.0, np.nan], [0, 1]]),
     np.array([[1.0, np.inf], [0, 1]])],
)
def test_svd_rejects_invalid_matrices(bad):
    with pytest.raises(ValueError):
        rec.svd_low_rank_reconstruct(bad, rank=1)


@pytest.mark.parametrize("kwargs", [
    {}, {"rank": 0}, {"rank": 5}, {"rank": 1, "min_energy_retention": 0.5},
    {"min_energy_retention": 0.0}, {"min_energy_retention": 1.5},
    {"min_energy_retention": float("nan")}, {"rank": True},
])
def test_svd_rejects_invalid_rank_args(kwargs):
    with pytest.raises(ValueError):
        rec.svd_low_rank_reconstruct(_matrix(shape=(4, 4)), **kwargs)


def _cand(cid, kind, ho, gen, tier, params, lat, cost, cap="cap"):
    return rec.ReconstructionCandidate(
        candidate_id=cid, capability_id=cap, kind=kind, held_out_score=ho,
        generalization_score=gen, portability_tier=tier, param_count=params,
        latency_ms=lat, cost_usd=cost)


K = rec.ReconstructionKind
T = rec.PortabilityTier


def _six():
    return [
        _cand("orig", K.ORIGINAL_NEURAL, 0.90, 0.85, T.WEIGHT_LOCKED, 1_000_000, 10.0, 0.010),
        _cand("svd", K.LOW_RANK_SVD, 0.88, 0.84, T.ADAPTER_PORTABLE, 200_000, 6.0, 0.004),
        _cand("math", K.MATHEMATICAL_FUNCTION, 0.80, 0.90, T.MATHEMATICAL_FORM, 50, 0.1, 0.0001),
        _cand("sym", K.SYMBOLIC_ALGORITHM, 0.70, 0.95, T.SYMBOLIC_PURE, 10, 0.05, 0.00005),
        _cand("hyb", K.HYBRID_NEURAL_SYMBOLIC, 0.89, 0.88, T.HYBRID_RUNTIME, 300_000, 8.0, 0.006),
        _cand("dist", K.DISTILLED_ADAPTER, 0.60, 0.50, T.ADAPTER_PORTABLE, 400_000, 9.0, 0.008),
    ]


def test_enums_cover_spec():
    assert {k.value for k in K} == {
        "original_neural", "low_rank_svd", "mathematical_function", "symbolic_algorithm",
        "hybrid_neural_symbolic", "distilled_adapter"}
    assert [int(t) for t in T] == [1, 2, 3, 4, 5]


def test_pareto_frontier_exact_across_all_six_kinds():
    rep = rec.compare_reconstructions(_six())
    # "dist" is dominated by "svd" on every axis (worse score/gen, same tier, more params/lat/cost).
    assert "dist" not in rep.pareto_frontier_ids
    assert set(rep.pareto_frontier_ids) == {"orig", "svd", "math", "sym", "hyb"}
    assert rep.feasible and rep.winner is not None
    assert rep.winner.candidate_id in rep.pareto_frontier_ids
    assert rep.ranking[0] == rep.winner.candidate_id
    assert list(rep.ranking) == sorted(rep.ranking, key=lambda c: (-rep.utilities[c], c))


def test_winner_follows_weights_and_is_deterministic():
    quality = rec.compare_reconstructions(_six(), weights={"held_out_score": 1.0})
    assert quality.winner.candidate_id == "orig"
    portable = rec.compare_reconstructions(_six(), weights={"portability_tier": 1.0})
    assert portable.winner.candidate_id == "sym"
    cheap = rec.compare_reconstructions(_six(), weights={"cost_usd": 1.0})
    assert cheap.winner.candidate_id == "sym"
    again = rec.compare_reconstructions(list(reversed(_six())))
    assert again.winner.candidate_id == rec.compare_reconstructions(_six()).winner.candidate_id


def test_quality_floor_fail_closed_and_retention_vs_original():
    rep = rec.compare_reconstructions(_six(), min_held_out_score=0.85)
    assert set(rep.eligible_ids) == {"orig", "svd", "hyb"}
    assert "math" in rep.rejected and "sym" in rep.rejected
    rep2 = rec.compare_reconstructions(_six(), min_generalization_score=0.9)
    assert set(rep2.eligible_ids) == {"math", "sym"}
    rep3 = rec.compare_reconstructions(_six(), min_retention_vs_original=0.98)
    # floor = 0.98 * 0.90 = 0.882: svd (0.88) misses it, hyb (0.89) clears it
    assert set(rep3.eligible_ids) == {"orig", "hyb"}
    assert "svd" in rep3.rejected


def test_no_candidate_above_floor_is_infeasible():
    rep = rec.compare_reconstructions(_six(), min_held_out_score=0.99)
    assert rep.feasible is False and rep.winner is None
    assert rep.eligible_ids == () and rep.pareto_frontier_ids == ()
    assert len(rep.rejected) == 6


def test_retention_floor_ignored_without_original_baseline():
    cands = [c for c in _six() if c.kind is not K.ORIGINAL_NEURAL]
    rep = rec.compare_reconstructions(cands, min_retention_vs_original=0.99)
    assert rep.original_baseline_score is None
    assert len(rep.eligible_ids) == 5


def test_candidate_validation_is_fail_closed():
    base = dict(candidate_id="x", capability_id="c", kind=K.LOW_RANK_SVD, held_out_score=0.5,
                generalization_score=0.5, portability_tier=T.ADAPTER_PORTABLE, param_count=1,
                latency_ms=1.0, cost_usd=0.0)
    rec.ReconstructionCandidate(**base)
    for key, bad in [("held_out_score", float("nan")), ("generalization_score", float("inf")),
                     ("param_count", -1), ("latency_ms", -0.1), ("cost_usd", -1.0),
                     ("latency_ms", float("nan")), ("cost_usd", float("inf")),
                     ("candidate_id", "")]:
        with pytest.raises(ValueError):
            rec.ReconstructionCandidate(**{**base, key: bad})


def test_compare_rejects_duplicates_mixed_capabilities_and_empty():
    a = _cand("a", K.LOW_RANK_SVD, 0.5, 0.5, T.ADAPTER_PORTABLE, 1, 1.0, 0.0)
    with pytest.raises(ValueError):
        rec.compare_reconstructions([])
    with pytest.raises(ValueError):
        rec.compare_reconstructions([a, a])
    with pytest.raises(ValueError):
        rec.compare_reconstructions([a, _cand("b", K.LOW_RANK_SVD, 0.5, 0.5, T.ADAPTER_PORTABLE,
                                              1, 1.0, 0.0, cap="other")])
    with pytest.raises(ValueError):
        rec.compare_reconstructions([a], weights={"bogus": 1.0})


def test_svd_candidate_from_real_reconstruction_feeds_comparison():
    w = _matrix(5, (16, 16))
    r = rec.svd_low_rank_reconstruct(w, rank=8)
    c = rec.ReconstructionCandidate(
        "svd8", "cap", K.LOW_RANK_SVD, 0.8, 0.8, T.ADAPTER_PORTABLE, r.reconstructed_params,
        1.0, 0.001, spectral_energy_retained=r.spectral_energy_retained,
        reconstruction_error=r.frobenius_error)
    rep = rec.compare_reconstructions([c])
    assert rep.winner is c and rep.feasible


# =========================================================================== #
# #20 fusion
# =========================================================================== #
def test_ties_exact_hand_computed_trim_elect_disjoint_mean():
    # density 0.5 on 4 coords -> keep top-2 by magnitude per donor
    d1 = np.array([4.0, -1.0, 0.5, 3.0])    # keeps 4, 3
    d2 = np.array([-5.0, 2.0, 0.1, 0.2])    # keeps -5, 2
    d3 = np.array([6.0, 0.3, -0.4, 0.2])    # keeps 6, -0.4
    r = fus.ties_merge([d1, d2, d3], density=0.5)
    # coord0: trimmed 4,-5,6 sum=5>0 -> +; agreeing {4,6}; mean=5 (NOT (4-5+6)/3 and not /3 of agreeing)
    # coord1: trimmed 0,2,0 -> +; only d2 -> 2
    # coord2: trimmed 0,0,-0.4 -> - ; -0.4
    # coord3: trimmed 3,0,0 -> + ; 3
    assert np.allclose(r.merged_delta, [5.0, 2.0, -0.4, 3.0])
    assert r.elected_sign.tolist() == [1, 1, -1, 1]
    assert r.agreeing_donor_counts.tolist() == [2, 1, 1, 1]
    assert r.trimmed_sparsity_per_donor == (0.5, 0.5, 0.5)
    # disagreeing donor excluded from the denominator: plain mean would be 5/3
    assert r.merged_delta[0] != pytest.approx(5.0 / 3.0)


def test_ties_weights_use_agreeing_weight_sum_only():
    a = np.array([2.0, 1.0])
    b = np.array([4.0, -3.0])
    c = np.array([-1.0, -0.5])
    r = fus.ties_merge([a, b, c], density=1.0, weights=[1.0, 2.0, 1.0])
    # coord0: weighted sum 2+8-1=9>0 -> +; agree a(w1),b(w2): (2*1+4*2)/3
    assert r.merged_delta[0] == pytest.approx(10.0 / 3.0)
    # coord1: 1-6-0.5=-5.5<0 -> -; agree b(w2), c(w1): (-3*2 + -0.5*1)/3
    assert r.merged_delta[1] == pytest.approx(-6.5 / 3.0)


def test_ties_exact_tie_gives_zero_and_zero_donor_is_clean():
    r = fus.ties_merge([np.array([1.0, 2.0]), np.array([-1.0, 0.0])], density=1.0)
    assert r.elected_sign.tolist() == [0, 1]
    assert r.merged_delta.tolist() == [0.0, 2.0]
    z = fus.ties_merge([np.zeros(4), np.array([1.0, 0, 0, 0])], density=0.25)
    assert z.merged_delta.tolist() == [1.0, 0, 0, 0]
    assert z.trimmed_sparsity_per_donor[0] == 1.0


def test_ties_density_k_uses_ceil_and_keeps_at_least_one():
    d = np.arange(1.0, 11.0)
    r = fus.ties_merge([d], density=0.25)  # ceil(2.5)=3 -> keep 8,9,10
    assert np.count_nonzero(r.merged_delta) == 3
    assert r.merged_delta[-3:].tolist() == [8.0, 9.0, 10.0]
    r1 = fus.ties_merge([d], density=1e-9)
    assert np.count_nonzero(r1.merged_delta) == 1 and r1.merged_delta[-1] == 10.0


def test_ties_rescale_restores_norm():
    rng = np.random.default_rng(3)
    ds = [rng.normal(size=50) for _ in range(3)]
    r = fus.ties_merge(ds, density=0.2, rescale=True)
    assert np.linalg.norm(r.merged_delta) == pytest.approx(np.mean([np.linalg.norm(d) for d in ds]))


@pytest.mark.parametrize("kw", [{"density": 0.0}, {"density": 1.5}, {"density": float("nan")},
                                {"weights": [1.0, 0.0]}, {"weights": [1.0]}, {"weights": [1.0, -1.0]}])
def test_ties_rejects_invalid_params(kw):
    with pytest.raises(ValueError):
        fus.ties_merge([np.ones(3), np.ones(3)], **kw)


@pytest.mark.parametrize("deltas", [[], [np.ones(3), np.ones(4)], [np.array([1.0, np.nan])],
                                    [np.array([np.inf, 1.0])], [np.array([])]])
def test_ties_and_dare_reject_invalid_deltas(deltas):
    with pytest.raises(ValueError):
        fus.ties_merge(deltas)
    with pytest.raises(ValueError):
        fus.dare_merge(deltas)


def test_dare_reproducible_and_seed_sensitive():
    ds = [np.random.default_rng(i).normal(size=200) for i in range(3)]
    a = fus.dare_merge(ds, drop_rate=0.5, seed=7)
    b = fus.dare_merge(ds, drop_rate=0.5, seed=7)
    c = fus.dare_merge(ds, drop_rate=0.5, seed=8)
    assert np.array_equal(a.merged_delta, b.merged_delta)
    assert not np.array_equal(a.merged_delta, c.merged_delta)


def test_dare_rescale_exact_for_single_donor_and_unbiased_in_expectation():
    d = np.full(20000, 2.0)
    r = fus.dare_merge([d], drop_rate=0.75, seed=1)
    vals = set(np.unique(r.merged_delta).tolist())
    assert vals <= {0.0, 8.0}  # survivors scaled by 1/(1-0.75)=4
    assert r.merged_delta.mean() == pytest.approx(2.0, rel=0.05)
    assert r.kept_fraction_per_donor[0] == pytest.approx(0.25, abs=0.02)


def test_dare_zero_drop_is_plain_weighted_mean_and_ties_option():
    a, b = np.array([1.0, 2.0]), np.array([3.0, -4.0])
    r = fus.dare_merge([a, b], drop_rate=0.0, weights=[1.0, 3.0])
    assert np.allclose(r.merged_delta, (a + 3 * b) / 4)
    t = fus.dare_merge([a, b], drop_rate=0.0, use_ties=True, ties_density=1.0)
    assert t.used_ties and np.allclose(t.merged_delta, fus.ties_merge([a, b], density=1.0).merged_delta)


@pytest.mark.parametrize("p", [1.0, 1.5, -0.01, float("nan"), float("inf")])
def test_dare_rejects_invalid_drop_rate(p):
    with pytest.raises(ValueError):
        fus.dare_merge([np.ones(3)], drop_rate=p)


DM = fus.DonorMetrics
GM = fus.FusionMode


def test_gain_gate_super_additive_accepts():
    d = fus.validate_fusion_gain(DM("f", 0.92, 0.02), [DM("a", 0.80, 0.01), DM("b", 0.85, 0.01)])
    assert d.accepted and d.is_super_additive
    assert d.gain_over_best_donor == pytest.approx(0.07)
    assert d.cost_delta_vs_cheapest_donor == pytest.approx(0.01)
    assert d.best_donor_id == "b"


def test_gain_gate_strict_pareto_accepts_cheaper_equal_quality():
    d = fus.validate_fusion_gain(DM("f", 0.85, 0.005), [DM("a", 0.80, 0.01), DM("b", 0.85, 0.01)])
    assert not d.is_super_additive
    assert d.is_strict_pareto and d.accepted and d.dominated_by == ()
    assert d.strictly_dominates_any


def test_gain_gate_rejects_dominated_fusion():
    d = fus.validate_fusion_gain(DM("f", 0.80, 0.02), [DM("a", 0.85, 0.01)])
    assert not d.accepted and d.dominated_by == ("a",)


def test_gain_gate_rejects_degenerate_zero_cost_zero_score():
    d = fus.validate_fusion_gain(DM("f", 0.0, 0.0), [DM("a", 0.85, 0.01), DM("b", 0.7, 0.02)])
    assert not d.is_strict_pareto and not d.accepted  # fails the score-ratio guard
    assert any("below" in r for r in d.reasons)


def test_gain_gate_rejects_no_gain_no_cheaper():
    d = fus.validate_fusion_gain(DM("f", 0.85, 0.02), [DM("a", 0.85, 0.01), DM("b", 0.5, 0.05)])
    assert not d.accepted


@pytest.mark.parametrize("fused,donors", [
    (DM("f", 1.0, 0.0), []),
    (DM("f", float("nan"), 0.0), [DM("a", 0.5, 0.1)]),
    (DM("f", 0.9, float("inf")), [DM("a", 0.5, 0.1)]),
    (DM("f", 0.9, -0.1), [DM("a", 0.5, 0.1)]),
    (DM("f", 0.9, 0.1), [DM("a", float("nan"), 0.1)]),
    (DM("f", 0.9, 0.1), [DM("a", 0.5, -1.0)]),
])
def test_gain_gate_fail_closed_on_invalid_metrics(fused, donors):
    d = fus.validate_fusion_gain(fused, donors)
    assert d.accepted is False and d.valid_inputs is False


def test_fuse_strategy_routes_each_task_to_best_donor():
    r = fus.fuse_capabilities(GM.STRATEGY, [
        {"id": "a", "task_scores": {"t1": 0.9, "t2": 0.2}},
        {"id": "b", "task_scores": {"t1": 0.5, "t2": 0.8, "t3": 0.7}}])
    assert r.payload["routing"] == {"t1": "a", "t2": "b", "t3": "b"}
    assert r.payload["score"] == pytest.approx((0.9 + 0.8 + 0.7) / 3)


def test_fuse_feature_averages_shared_and_unions_rest():
    r = fus.fuse_capabilities(GM.FEATURE, [
        {"id": "a", "features": {"f": [1.0, 2.0], "only_a": [1.0]}},
        {"id": "b", "features": {"f": [3.0, 6.0]}}], weights=[1.0, 1.0])
    assert np.allclose(r.payload["features"]["f"], [2.0, 4.0])
    assert set(r.payload["features"]) == {"f", "only_a"}
    assert r.payload["provenance"]["f"] == ["a", "b"]


def test_fuse_neural_ties_and_dare():
    d1, d2 = np.array([4.0, -1.0, 0.5, 3.0]), np.array([-5.0, 2.0, 0.1, 0.2])
    t = fus.fuse_capabilities(GM.NEURAL, [{"id": "a", "delta": d1}, {"id": "b", "delta": d2}],
                              method="ties", density=1.0)
    assert np.allclose(t.payload["merged_delta"],
                       fus.ties_merge([d1, d2], density=1.0).merged_delta)
    dr = fus.fuse_capabilities(GM.NEURAL, [{"id": "a", "delta": d1}, {"id": "b", "delta": d2}],
                               method="dare", drop_rate=0.5, seed=3)
    assert np.array_equal(dr.payload["merged_delta"],
                          fus.dare_merge([d1, d2], drop_rate=0.5, seed=3).merged_delta)
    with pytest.raises(ValueError):
        fus.fuse_capabilities(GM.NEURAL, [{"id": "a", "delta": d1}], method="nope")


def test_fuse_mathematical_blends_polynomials_with_padding():
    r = fus.fuse_capabilities(GM.MATHEMATICAL, [
        {"id": "a", "coefficients": [1.0, 2.0]}, {"id": "b", "coefficients": [3.0, 0.0, 4.0]}],
        eval_points=[0.0, 1.0, 2.0])
    assert np.allclose(r.payload["coefficients"], [2.0, 1.0, 2.0])
    assert r.payload["degree"] == 2
    assert np.allclose(r.payload["values"], [2.0, 5.0, 12.0])


def test_fuse_expert_builds_routing_table():
    r = fus.fuse_capabilities(GM.EXPERT, [
        {"id": "a", "domain_scores": {"math": 0.9, "code": 0.4}},
        {"id": "b", "domain_scores": {"math": 0.5, "code": 0.8, "law": 0.6}}])
    assert r.payload["routing_table"] == {"code": "b", "law": "b", "math": "a"}
    assert r.payload["experts_used"] == ["a", "b"]


def test_fuse_knowledge_resolves_conflicts_by_confidence():
    r = fus.fuse_capabilities(GM.KNOWLEDGE, [
        {"id": "a", "facts": {"cap": ("Paris", 0.9), "x": (1, 0.5)}},
        {"id": "b", "facts": {"cap": ("Lyon", 0.4), "y": (2, 0.7)}}])
    assert r.payload["facts"] == {"cap": "Paris", "x": 1, "y": 2}
    assert r.payload["conflicts"] == {"cap": ["a", "b"]}
    assert r.payload["source"]["cap"] == "a"


def test_fuse_distillation_soft_targets_are_distributions():
    la = np.array([[2.0, 0.0, -1.0], [0.0, 3.0, 0.0]])
    lb = np.array([[1.0, 1.5, 0.0], [0.0, 2.0, 1.0]])
    r = fus.fuse_capabilities(GM.DISTILLATION, [{"id": "a", "logits": la}, {"id": "b", "logits": lb}],
                              temperature=1.0)
    soft = r.payload["soft_targets"]
    assert soft.shape == (2, 3) and np.allclose(soft.sum(axis=1), 1.0)
    ea = np.exp(la) / np.exp(la).sum(1, keepdims=True)
    eb = np.exp(lb) / np.exp(lb).sum(1, keepdims=True)
    assert np.allclose(soft, (ea + eb) / 2)
    assert r.payload["hard_labels"].tolist() == [0, 1]


def test_fuse_runtime_cascade_expected_cost():
    r = fus.fuse_capabilities(GM.RUNTIME, [
        {"id": "big", "cost_usd": 1.0, "accept_rate": 1.0},
        {"id": "small", "cost_usd": 0.1, "accept_rate": 0.6}])
    assert r.payload["cascade"] == ["small", "big"]
    assert r.payload["expected_cost_usd"] == pytest.approx(0.1 + 0.4 * 1.0)
    assert r.payload["fallthrough_probability"] == pytest.approx(0.0)


def test_all_eight_modes_are_implemented():
    assert {m.value for m in GM} == {"strategy", "feature", "neural", "mathematical", "expert",
                                     "knowledge", "distillation", "runtime"}
    from tools.cere_intelligence.subsystems.fusion import _DISPATCH
    assert set(_DISPATCH) == set(GM)


def test_fuse_capabilities_applies_gain_gate_and_validates_inputs():
    donors = [{"id": "a", "cost_usd": 0.1}, {"id": "b", "cost_usd": 0.2}]
    ok = fus.fuse_capabilities(GM.RUNTIME, donors, fused_metrics=DM("f", 0.95, 0.15),
                               donor_metrics=[DM("a", 0.8, 0.1), DM("b", 0.85, 0.2)])
    assert ok.accepted is True
    bad = fus.fuse_capabilities(GM.RUNTIME, donors, fused_metrics=DM("f", 0.5, 0.5),
                                donor_metrics=[DM("a", 0.8, 0.1), DM("b", 0.85, 0.2)])
    assert bad.accepted is False
    assert fus.fuse_capabilities(GM.RUNTIME, donors).accepted is None
    with pytest.raises(ValueError):
        fus.fuse_capabilities(GM.RUNTIME, donors, fused_metrics=DM("f", 0.5, 0.5))
    with pytest.raises(ValueError):
        fus.fuse_capabilities(GM.RUNTIME, [])
    with pytest.raises(ValueError):
        fus.fuse_capabilities(GM.RUNTIME, [{"id": "a"}])  # missing cost_usd
    with pytest.raises(ValueError):
        fus.fuse_capabilities(GM.RUNTIME, [{"id": "a", "cost_usd": 1}, {"id": "a", "cost_usd": 2}])
    json.dumps(ok.to_dict())


# =========================================================================== #
# #21 interference
# =========================================================================== #
def test_sign_conflict_rate_exact():
    a = np.array([1.0, -2.0, 3.0, 0.0, 5.0])
    b = np.array([1.0, 2.0, -3.0, 4.0, 0.0])
    # mutually active: idx 0,1,2 -> conflicts at 1,2 -> 2/3
    assert itf.compute_sign_conflict_rate(a, b) == pytest.approx(2 / 3)
    assert itf.compute_sign_conflict_rate(a, a) == 0.0
    assert itf.compute_sign_conflict_rate(a, -a) == 1.0
    assert itf.compute_sign_conflict_rate(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    assert itf.compute_sign_conflict_rate(np.array([1e-13, 1.0]), np.array([-1.0, 1.0])) == 0.0


@pytest.mark.parametrize("a,b", [(np.ones(3), np.ones(4)), (np.array([np.nan, 1.0]), np.ones(2)),
                                 (np.ones(2), np.array([np.inf, 1.0])), (np.array([]), np.array([]))])
def test_sign_conflict_rejects_invalid(a, b):
    with pytest.raises(ValueError):
        itf.compute_sign_conflict_rate(a, b)


def test_cosine_matrix_symmetry_and_antiparallel_detection():
    rng = np.random.default_rng(0)
    v = rng.normal(size=32)
    w = rng.normal(size=32)
    rep = itf.compute_cosine_interference_matrix({"a": v, "b": -v, "c": w})
    m = rep.cosine_matrix
    assert np.allclose(m, m.T) and np.allclose(np.diag(m), 1.0)
    assert m[0, 1] == pytest.approx(-1.0)
    assert m[0, 2] == pytest.approx(np.dot(v, w) / (np.linalg.norm(v) * np.linalg.norm(w)))
    assert rep.worst_negative_cosine_pair == ("a", "b")
    assert rep.worst_negative_cosine == pytest.approx(-1.0)
    assert rep.worst_sign_conflict_pair == ("a", "b")
    assert rep.sign_conflict_matrix[0, 1] == 1.0
    assert np.allclose(rep.sign_conflict_matrix, rep.sign_conflict_matrix.T)


def test_multiway_cancellation_norm_ratio():
    v = np.array([1.0, 2.0, -1.0])
    aligned = itf.compute_cosine_interference_matrix({"a": v, "b": 2 * v, "c": 3 * v})
    assert aligned.norm_preservation_ratio == pytest.approx(1.0)
    cancel = itf.compute_cosine_interference_matrix({"a": v, "b": -v})
    assert cancel.norm_preservation_ratio == pytest.approx(0.0, abs=1e-12)
    tri = itf.compute_cosine_interference_matrix(
        {"a": np.array([1.0, 0]), "b": np.array([-0.5, math.sqrt(3) / 2]),
         "c": np.array([-0.5, -math.sqrt(3) / 2])})
    assert tri.norm_preservation_ratio == pytest.approx(0.0, abs=1e-12)
    orth = itf.compute_cosine_interference_matrix({"a": np.array([1.0, 0]), "b": np.array([0.0, 1])})
    assert orth.norm_preservation_ratio == pytest.approx(math.sqrt(2) / 2)
    assert orth.worst_negative_cosine_pair is None


def test_cosine_matrix_rejects_invalid():
    for bad in ({}, {"a": np.ones(2), "b": np.ones(3)}, {"a": np.array([np.nan, 1.0])}):
        with pytest.raises(ValueError):
            itf.compute_cosine_interference_matrix(bad)
    single = itf.compute_cosine_interference_matrix({"a": np.ones(3)})
    assert single.norm_preservation_ratio == pytest.approx(1.0)


def test_task_degradation_contingency_and_blocking():
    base = {"t1": True, "t2": True, "t3": False, "t4": True, "t5": False}
    merged = {"t1": True, "t2": False, "t3": True, "t4": True, "t5": False}
    rep = itf.evaluate_task_degradation(base, merged)
    assert (rep.n11, rep.n10, rep.n01, rep.n00) == (2, 1, 1, 1)
    assert rep.degradation_rate == pytest.approx(1 / 3)
    assert rep.regressed_tasks == ("t2",) and rep.blocked
    assert not itf.evaluate_task_degradation(base, merged, max_allowed_n10=1).blocked
    clean = itf.evaluate_task_degradation(base, {**base, "t3": True})
    assert clean.n10 == 0 and not clean.blocked


def test_task_degradation_fail_closed():
    with pytest.raises(ValueError):
        itf.evaluate_task_degradation({}, {})
    with pytest.raises(ValueError):
        itf.evaluate_task_degradation({"a": True}, {"b": True})
    with pytest.raises(ValueError):
        itf.evaluate_task_degradation({"a": True}, {"a": 1})
    with pytest.raises(ValueError):
        itf.evaluate_task_degradation({"a": True}, {"a": True}, max_allowed_n10=-1)


P = itf.PrecisionDtype


def _prof(cid, prec=P.FP32, ns=None, mods=("q_proj", "v_proj"), delta=None, outcomes=None, **kw):
    return itf.CapabilityProfile(cid, prec, ns or f"ns_{cid}", mods, delta, outcomes, **kw)


def _matrix_with(*profiles, **kw):
    m = itf.CompatibilityMatrix(**kw)
    for p in profiles:
        m.register(p)
    return m


def test_compat_allows_aligned_float_merge():
    d = np.array([1.0, 2.0, 3.0, -1.0])
    m = _matrix_with(_prof("a", P.FP32, delta=d), _prof("b", P.BF16, delta=d * 0.9 + 0.1))
    dec = m.check_merge_allowed(["a", "b"])
    assert dec.allowed and dec.blocking_reasons == ()
    assert dec.norm_preservation_ratio == pytest.approx(1.0, abs=1e-2)
    assert {P.FP32, P.BF16, P.FP16} == {p for p in P if p in itf._FLOAT_FULL}


def test_compat_blocks_destructive_sign_conflict_and_cosine():
    d = np.array([1.0, 2.0, 3.0, -1.0])
    m = _matrix_with(_prof("a", delta=d), _prof("b", delta=-d))
    dec = m.check_merge_allowed(["a", "b"])
    assert not dec.allowed
    text = " ".join(dec.blocking_reasons)
    assert "sign conflict" in text and "cosine" in text
    assert dec.norm_preservation_ratio == pytest.approx(0.0, abs=1e-12)


def test_compat_thresholds_are_configurable():
    a = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -0.1])
    b = np.ones(10)
    strict = _matrix_with(_prof("a", delta=a), _prof("b", delta=b), max_sign_conflict_rate=0.05)
    loose = _matrix_with(_prof("a", delta=a), _prof("b", delta=b), max_sign_conflict_rate=0.2)
    assert not strict.check_merge_allowed(["a", "b"]).allowed
    assert loose.check_merge_allowed(["a", "b"]).allowed
    assert itf.CompatibilityMatrix().max_sign_conflict_rate == 0.35
    assert itf.CompatibilityMatrix().min_cosine_similarity == -0.15
    assert itf.CompatibilityMatrix().max_allowed_n10 == 0


@pytest.mark.parametrize("pa,pb,blocked", [
    (P.SYMBOLIC, P.FP32, True), (P.INT4, P.FP32, True), (P.INT8, P.BF16, True),
    (P.INT4, P.INT8, True), (P.FP32, P.BF16, False), (P.FP16, P.BF16, False),
    (P.INT4, P.INT4, False), (P.SYMBOLIC, P.SYMBOLIC, False),
])
def test_compat_precision_rules(pa, pb, blocked):
    m = _matrix_with(_prof("a", pa), _prof("b", pb))
    dec = m.check_merge_allowed(["a", "b"])
    assert dec.allowed is (not blocked)
    if blocked:
        assert any("precision" in r for r in dec.blocking_reasons)


def test_compat_dequantized_int4_fp32_is_allowed():
    m = _matrix_with(_prof("a", P.INT4, dequantized=True), _prof("b", P.FP32))
    assert m.check_merge_allowed(["a", "b"]).allowed


@pytest.mark.parametrize("pa,da,pb,db,blocked", [
    (P.INT4, False, P.INT8, True, True),
    (P.INT4, False, P.FP32, True, True),
    (P.INT4, True, P.FP32, False, False),
    (P.INT4, True, P.INT8, True, False),
])
def test_compat_every_quantized_side_must_be_dequantized(pa, da, pb, db, blocked):
    m = _matrix_with(_prof("a", pa, dequantized=da), _prof("b", pb, dequantized=db))
    dec = m.check_merge_allowed(["a", "b"])
    assert dec.allowed is (not blocked)
    if blocked:
        assert any("precision" in r for r in dec.blocking_reasons)
    # symmetric in argument order
    m2 = _matrix_with(_prof("a", pb, dequantized=db), _prof("b", pa, dequantized=da))
    assert m2.check_merge_allowed(["a", "b"]).allowed is (not blocked)


def test_svd_rejects_bool_min_energy_retention():
    with pytest.raises((TypeError, ValueError)):
        rec.svd_low_rank_reconstruct(_matrix(shape=(4, 4)), min_energy_retention=True)


def test_sign_conflict_rejects_bool_eps():
    with pytest.raises((TypeError, ValueError)):
        itf.compute_sign_conflict_rate(np.array([1.0, -1.0]), np.array([1.0, 1.0]), eps=True)


def test_compat_empty_baseline_outcomes_fail_closed_no_profile_fallback():
    d = np.array([1.0, 2.0, 3.0])
    good = {"t1": True, "t2": True}
    m = _matrix_with(_prof("cap_a", ns="na", delta=d, outcomes=good),
                     _prof("cap_b", ns="nb", delta=d, outcomes=good))
    merged = {"t1": True, "t2": True}
    assert m.check_merge_allowed(["cap_a", "cap_b"], merged_outcomes=merged).allowed
    dec = m.check_merge_allowed(["cap_a", "cap_b"], baseline_outcomes={"cap_a": {}},
                                merged_outcomes=merged)
    assert not dec.allowed
    assert any("task outcome check failed" in r for r in dec.blocking_reasons)


def _two_cap_matrix(a_out, b_out):
    d = np.array([1.0, 2.0, 3.0])
    return _matrix_with(_prof("cap_a", ns="na", delta=d, outcomes=a_out),
                        _prof("cap_b", ns="nb", delta=d, outcomes=b_out))


def test_compat_empty_second_source_baseline_fails_closed_without_keyerror():
    m = _two_cap_matrix({"t1": True, "t2": True}, {"t1": True, "t2": True})
    dec = m.check_merge_allowed(["cap_a", "cap_b"], baseline_outcomes={"cap_b": {}},
                                merged_outcomes={"t1": True, "t2": True})
    assert dec.allowed is False
    assert any("task outcome check failed" in r for r in dec.blocking_reasons)


@pytest.mark.parametrize("a_out,b_out", [
    ({"t1": True, "t2": True}, {"t1": True}),
    ({"t1": True}, {"t1": True, "t2": True}),
    ({"t1": True, "t2": True}, {"t1": True, "t3": True}),
])
def test_compat_mismatched_task_keys_fail_closed_both_directions(a_out, b_out):
    m = _two_cap_matrix(a_out, b_out)
    dec = m.check_merge_allowed(["cap_a", "cap_b"],
                                merged_outcomes={"t1": True, "t2": True, "t3": True})
    assert dec.allowed is False
    assert any("task outcome check failed" in r for r in dec.blocking_reasons)


def test_compat_non_bool_baseline_outcome_fails_closed():
    m = _two_cap_matrix({"t1": True}, {"t1": True})
    dec = m.check_merge_allowed(["cap_a", "cap_b"], baseline_outcomes={"cap_b": {"t1": 1}},
                                merged_outcomes={"t1": True})
    assert dec.allowed is False
    assert any("must be bool" in r for r in dec.blocking_reasons)


def test_fuse_strategy_raises_when_task_has_no_scoring_donor():
    with pytest.raises(ValueError):
        fus.fuse_capabilities(GM.STRATEGY, [
            {"id": "a", "task_scores": {"t1": 0.5, "t2": None}},
            {"id": "b", "task_scores": {"t1": 0.7, "t2": None}},
        ])


def test_audit_missing_prerequisites_bare_str_is_single_capability():
    g = dep.CapabilityDependencyGraph()
    audit = g.audit_missing_prerequisites("cap_a")
    assert audit.checked == ("cap_a",)  # not ('c', 'a', 'p', '_', 'a')
    assert not audit.is_clean
    assert audit.missing == (("cap_a", "cap_a", dep.DependencyType.HARD_PREREQUISITE),)


def test_compat_blocks_routing_collision_and_target_modules():
    m = _matrix_with(_prof("a", ns="shared"), _prof("b", ns="shared"))
    dec = m.check_merge_allowed(["a", "b"])
    assert not dec.allowed and any("routing" in r for r in dec.blocking_reasons)
    m2 = _matrix_with(_prof("a", mods=("q_proj",)), _prof("b", mods=("mlp_up",)))
    dec2 = m2.check_merge_allowed(["a", "b"])
    assert not dec2.allowed and any("target_modules" in r for r in dec2.blocking_reasons)


def test_compat_blocks_unknown_capability_duplicate_and_singleton():
    m = _matrix_with(_prof("a"), _prof("b"))
    assert any("unregistered" in r for r in m.check_merge_allowed(["a", "ghost"]).blocking_reasons)
    assert not m.check_merge_allowed(["a"]).allowed
    assert not m.check_merge_allowed(["a", "a"]).allowed
    with pytest.raises(ValueError):
        m.register(_prof("a"))


@pytest.mark.parametrize("bad", [np.array([1.0, np.nan]), np.array([np.inf, 1.0])])
def test_compat_blocks_nan_inf_deltas(bad):
    m = _matrix_with(_prof("a", delta=bad), _prof("b", delta=np.array([1.0, 1.0])))
    dec = m.check_merge_allowed(["a", "b"])
    assert not dec.allowed and any("NaN/Inf" in r for r in dec.blocking_reasons)


def test_compat_blocks_delta_shape_mismatch():
    m = _matrix_with(_prof("a", delta=np.ones(3)), _prof("b", delta=np.ones(4)))
    assert not m.check_merge_allowed(["a", "b"]).allowed


def test_compat_n10_regression_blocks_merge():
    d = np.array([1.0, 2.0, 3.0])
    a_out = {"t1": True, "t2": False, "t3": True}
    b_out = {"t1": False, "t2": True, "t3": False}
    m = _matrix_with(_prof("a", delta=d, outcomes=a_out), _prof("b", delta=d, outcomes=b_out))
    # union solved = all three; merged loses t3 -> n10 = 1
    dec = m.check_merge_allowed(["a", "b"], merged_outcomes={"t1": True, "t2": True, "t3": False})
    assert not dec.allowed and dec.task_degradation.n10 == 1
    assert any("n10=1" in r for r in dec.blocking_reasons)
    ok = m.check_merge_allowed(["a", "b"], merged_outcomes={"t1": True, "t2": True, "t3": True})
    assert ok.allowed and ok.task_degradation.n10 == 0
    lenient = _matrix_with(_prof("a", delta=d, outcomes=a_out), _prof("b", delta=d, outcomes=b_out),
                           max_allowed_n10=1)
    assert lenient.check_merge_allowed(
        ["a", "b"], merged_outcomes={"t1": True, "t2": True, "t3": False}).allowed
    # missing source outcomes -> fail closed
    m2 = _matrix_with(_prof("a", delta=d), _prof("b", delta=d))
    assert not m2.check_merge_allowed(["a", "b"], merged_outcomes={"t1": True}).allowed


def test_compat_constructor_rejects_bad_thresholds():
    for kw in ({"max_sign_conflict_rate": float("nan")}, {"max_sign_conflict_rate": 2.0},
               {"min_cosine_similarity": -2.0}, {"max_allowed_n10": -1}):
        with pytest.raises(ValueError):
            itf.CompatibilityMatrix(**kw)


# =========================================================================== #
# #22 dependencies
# =========================================================================== #
DT = dep.DependencyType


def _graph():
    g = dep.CapabilityDependencyGraph()
    for c in ("tokenizer", "arith", "algebra", "calculus", "plot"):
        g.add_capability(c)
    g.add_dependency("arith", "tokenizer", DT.DATA_SCHEMA)
    g.add_dependency("algebra", "arith")
    g.add_dependency("calculus", "algebra")
    g.add_dependency("calculus", "arith", DT.RUNTIME)
    g.add_dependency("plot", "calculus", DT.SOFT_ENHANCEMENT)
    return g


def test_dependency_types_and_edge_direction():
    g = _graph()
    assert g.dependencies_of("arith") == {"tokenizer": DT.DATA_SCHEMA}
    assert g.dependencies_of("calculus") == {"algebra": DT.HARD_PREREQUISITE, "arith": DT.RUNTIME}
    assert {t.value for t in DT} == {"HARD_PREREQUISITE", "DATA_SCHEMA", "ROUTING", "RUNTIME",
                                     "SOFT_ENHANCEMENT"}


def test_topological_sort_deterministic_and_prereqs_first():
    g = _graph()
    order = g.topological_sort()
    assert order == ["tokenizer", "arith", "algebra", "calculus", "plot"]
    assert order == g.topological_sort()
    for cap in g.capabilities:
        for pre in g.dependencies_of(cap):
            assert order.index(pre) < order.index(cap)
    g2 = dep.CapabilityDependencyGraph()
    for c in ("z", "m", "a"):
        g2.add_capability(c)
    assert g2.topological_sort() == ["a", "m", "z"]  # lexicographic tie-break


def test_topological_sort_soft_edges_optional():
    g = dep.CapabilityDependencyGraph()
    g.add_capability("a")
    g.add_capability("b")
    g.add_dependency("a", "b", DT.SOFT_ENHANCEMENT)
    assert g.topological_sort(include_soft=True) == ["b", "a"]
    assert g.topological_sort(include_soft=False) == ["a", "b"]


def test_self_loop_and_multi_hop_cycle_rejected_atomically():
    g = _graph()
    snapshot = {c: g.dependencies_of(c) for c in g.capabilities}
    with pytest.raises(dep.DependencyCycleError) as e1:
        g.add_dependency("arith", "arith")
    assert e1.value.cycle == ["arith", "arith"]
    with pytest.raises(dep.DependencyCycleError) as e2:
        g.add_dependency("tokenizer", "calculus")  # tokenizer->calculus->algebra->arith->tokenizer
    cyc = e2.value.cycle
    assert cyc[0] == cyc[-1] == "tokenizer" and "calculus" in cyc and "arith" in cyc
    assert {c: g.dependencies_of(c) for c in g.capabilities} == snapshot  # rolled back
    assert g.topological_sort()  # still a valid DAG
    assert isinstance(e2.value, ValueError)


def test_two_node_cycle_rejected():
    g = dep.CapabilityDependencyGraph()
    g.add_capability("a")
    g.add_capability("b")
    g.add_dependency("a", "b")
    with pytest.raises(dep.DependencyCycleError):
        g.add_dependency("b", "a")
    assert g.dependencies_of("b") == {}


def test_resolve_install_plan_transitive_with_installed_exclusion():
    g = _graph()
    full = g.resolve_install_plan(["calculus"])
    assert full.order == ("tokenizer", "arith", "algebra", "calculus")
    part = g.resolve_install_plan(["calculus"], installed={"tokenizer", "arith"})
    assert part.order == ("algebra", "calculus")
    assert part.already_installed == ("arith", "tokenizer")
    assert "plot" not in g.resolve_install_plan(["calculus"]).order
    assert g.resolve_install_plan(["plot"], include_soft=False).order == ("plot",)
    assert g.resolve_install_plan(["plot"], include_soft=True).order[-2:] == ("calculus", "plot")
    # installed targets yield an empty plan
    assert g.resolve_install_plan(["arith"], installed={"arith", "tokenizer"}).order == ()


def test_resolve_install_plan_fails_closed_on_missing():
    g = _graph()
    with pytest.raises(dep.MissingPrerequisiteError) as e:
        g.resolve_install_plan(["ghost"])
    assert e.value.missing == ["ghost"]
    g.add_capability("needy")
    g.add_dependency("needy", "phantom", allow_unregistered_prereq=True)
    with pytest.raises(dep.MissingPrerequisiteError) as e2:
        g.resolve_install_plan(["needy"])
    assert e2.value.missing == ["phantom"]
    with pytest.raises(dep.MissingPrerequisiteError):
        g.add_dependency("needy", "unknown_without_flag")
    with pytest.raises(ValueError):
        g.resolve_install_plan([])


def test_audit_missing_prerequisites_does_not_crash():
    g = _graph()
    assert g.audit_missing_prerequisites().is_clean
    g.add_dependency("plot", "renderer", DT.RUNTIME, allow_unregistered_prereq=True)
    g.add_dependency("arith", "blas", DT.ROUTING, allow_unregistered_prereq=True)
    audit = g.audit_missing_prerequisites()
    assert not audit.is_clean
    assert set(audit.missing) == {("plot", "renderer", DT.RUNTIME), ("arith", "blas", DT.ROUTING)}
    scoped = g.audit_missing_prerequisites(["algebra"])  # algebra -> arith -> blas
    assert scoped.missing == (("arith", "blas", DT.ROUTING),)
    assert g.audit_missing_prerequisites(["tokenizer"]).is_clean
    assert not g.audit_missing_prerequisites(["nonexistent"]).is_clean


def test_causal_prerequisite_explicit_scores():
    r = dep.verify_causal_prerequisite("calculus", "algebra", baseline_score=0.9, ablated_score=0.4)
    assert r.is_causal_prerequisite and r.performance_drop == pytest.approx(0.5)
    assert r.relative_drop == pytest.approx(0.5 / 0.9)
    n = dep.verify_causal_prerequisite("calculus", "plot", baseline_score=0.9, ablated_score=0.89)
    assert not n.is_causal_prerequisite


def test_causal_prerequisite_evaluator_ablates_the_prerequisite():
    calls = []

    def evaluator(active):
        calls.append(frozenset(active))
        score = 0.2
        if "algebra" in active:
            score += 0.6       # truly causal
        if "plot" in active:
            score += 0.01      # redundant
        return score

    stack = {"arith", "algebra", "plot"}
    causal = dep.verify_causal_prerequisite("calculus", "algebra", evaluator=evaluator, full_stack=stack)
    assert calls[0] == frozenset(stack) and calls[1] == frozenset(stack - {"algebra"})
    assert causal.is_causal_prerequisite and causal.performance_drop == pytest.approx(0.6)
    redundant = dep.verify_causal_prerequisite("calculus", "plot", evaluator=evaluator, full_stack=stack)
    assert not redundant.is_causal_prerequisite
    assert redundant.performance_drop == pytest.approx(0.01)


@pytest.mark.parametrize("kw", [
    {"baseline_score": float("nan"), "ablated_score": 0.1},
    {"baseline_score": 0.9, "ablated_score": float("inf")},
    {"baseline_score": 0.9, "ablated_score": 0.1, "min_drop_threshold": 0.0},
    {"baseline_score": 0.9, "ablated_score": 0.1, "min_drop_threshold": -1.0},
    {"baseline_score": 0.9, "ablated_score": 0.1, "min_drop_threshold": float("nan")},
    {"baseline_score": 0.9},
    {},
    {"evaluator": lambda s: 1.0},
    {"evaluator": lambda s: 1.0, "full_stack": {"a"}},  # prerequisite 'p' absent from the stack
    {"evaluator": lambda s: float("nan"), "full_stack": {"p"}},
    {"baseline_score": 0.9, "ablated_score": 0.1, "evaluator": lambda s: 1.0, "full_stack": {"p"}},
])
def test_causal_prerequisite_fail_closed(kw):
    with pytest.raises(ValueError):
        dep.verify_causal_prerequisite("c", "p", **kw)


# =========================================================================== #
# #23 minimality
# =========================================================================== #
def _impl(cid="c", score=0.90, params=1_000, rank=16, heads=8, experts=4, flops=1e9, lat=10.0, pre=()):
    return mn.ImplementationCandidate(cid, score, params, rank, heads, experts, flops, lat, tuple(pre))


def test_binary_search_exact_minimal_and_log_n_evaluations():
    values = list(range(1, 1025))
    calls = []

    def ev(v):
        calls.append(v)
        return 1.0 if v >= 300 else 0.5

    r = mn.binary_search_minimal_axis("params", values, ev, 1.0, 0.95)
    assert r.feasible and r.minimal_value == 300
    assert r.evaluations == len(calls) == len(set(calls))
    assert r.evaluations <= math.ceil(math.log2(len(values))) + 1 < 15 < len(values) // 50
    assert len(r.trace) == r.evaluations and ET_RE.match(r.timestamp_et)


def test_binary_search_edges_and_infeasible():
    ev = lambda v: v / 10.0
    assert mn.binary_search_minimal_axis("a", [1, 2, 9, 10], ev, 1.0, 0.95).minimal_value == 10
    assert mn.binary_search_minimal_axis("a", [1, 2, 9, 10], ev, 1.0, 0.1).minimal_value == 1
    inf = mn.binary_search_minimal_axis("a", [1, 2, 3], ev, 1.0, 0.95)
    assert not inf.feasible and inf.minimal_value is None and inf.evaluations == 1
    one = mn.binary_search_minimal_axis("a", [5], lambda v: 1.0, 1.0)
    assert one.minimal_value == 5 and one.evaluations == 1


def test_binary_search_validation():
    ev = lambda v: 1.0
    for args in (("a", [], ev, 1.0), ("a", [3, 1], ev, 1.0), ("a", [1], ev, 0.0),
                 ("a", [1], ev, float("nan")), ("a", [1, float("inf")], ev, 1.0)):
        with pytest.raises(ValueError):
            mn.binary_search_minimal_axis(*args)
    with pytest.raises(ValueError):
        mn.binary_search_minimal_axis("a", [1], ev, 1.0, min_retention_ratio=1.5)
    with pytest.raises(ValueError):
        mn.binary_search_minimal_axis("a", [1], lambda v: float("nan"), 1.0)


def test_candidate_validation():
    with pytest.raises(ValueError):
        _impl(params=0)
    for kw in ({"rank": -1}, {"heads": -1}, {"experts": -1}, {"flops": -1.0}, {"lat": -1.0},
               {"score": float("nan")}, {"flops": float("inf")}):
        with pytest.raises(ValueError):
            _impl(**kw)
    assert _impl(pre=("a", "b")).prereq_count == 2


def test_mode_a_compression_math_100m_to_12m():
    base = _impl("base", 0.90, 100_000_000, 64, 32, 8, 4e12, 120.0, ("p1", "p2", "p3"))
    small = _impl("small", 0.88, 12_000_000, 16, 8, 2, 4.8e11, 30.0, ("p1",))
    res = mn.find_minimal_implementation(base, candidates=[small])
    assert res.feasible and res.minimal is small
    assert res.compression_ratio == pytest.approx(100_000_000 / 12_000_000)
    assert res.compression_ratio == pytest.approx(8.333333333333334)
    assert res.param_reduction_pct == pytest.approx(88.0)
    assert res.retained_score == pytest.approx(0.88 / 0.90)
    assert res.relative_score_per_param == pytest.approx((0.88 / 12e6) / (0.90 / 100e6))
    assert res.axis_reduction_pct["params"] == pytest.approx(88.0)
    assert res.axis_reduction_pct["rank"] == pytest.approx(75.0)
    assert res.axis_reduction_pct["heads"] == pytest.approx(75.0)
    assert res.axis_reduction_pct["experts"] == pytest.approx(75.0)
    assert res.axis_reduction_pct["flops"] == pytest.approx(88.0)
    assert res.axis_reduction_pct["latency_ms"] == pytest.approx(75.0)
    assert res.axis_reduction_pct["prerequisites"] == pytest.approx(100 * 2 / 3)
    assert res.axis_compression_ratio["rank"] == pytest.approx(4.0)
    assert set(res.axis_reduction_pct) == set(mn.AXES) and len(mn.AXES) == 7
    assert ET_RE.match(res.timestamp_et)
    json.dumps(res.to_dict())


def test_mode_a_picks_smallest_feasible_with_deterministic_tiebreak():
    base = _impl("base", 1.0, 1000)
    cands = [
        _impl("big", 0.99, 800),
        _impl("tiny_bad", 0.5, 10),                       # infeasible
        _impl("m1", 0.96, 300, flops=2e9),
        _impl("m2", 0.96, 300, flops=1e9, lat=9.0),       # same params, fewer flops -> wins
        _impl("m3", 0.96, 300, flops=1e9, lat=9.0, rank=8),  # tie on flops/lat; fewer rank wins
    ]
    res = mn.find_minimal_implementation(base, candidates=cands)
    assert res.minimal.candidate_id == "m3"
    assert mn.find_minimal_implementation(base, candidates=list(reversed(cands))).minimal.candidate_id == "m3"
    by_lat = mn.find_minimal_implementation(
        base, candidates=[_impl("a", 0.97, 500, lat=1.0), _impl("b", 0.97, 100, lat=50.0)],
        primary_axis="latency_ms")
    assert by_lat.minimal.candidate_id == "a"
    weighted = mn.find_minimal_implementation(
        base, candidates=[_impl("a", 0.97, 500, lat=1.0), _impl("b", 0.97, 100, lat=50.0)],
        axis_weights={"params": 1.0, "latency_ms": 1.0})
    assert weighted.minimal.candidate_id in {"a", "b"}
    assert weighted.minimal.candidate_id == "a"  # (0.5+0.1)=0.6 < (0.1+5.0)


def test_mode_a_retention_boundary_inclusive():
    base = _impl("base", 1.0, 1000)
    res = mn.find_minimal_implementation(base, candidates=[_impl("edge", 0.95, 10)])
    assert res.feasible
    res2 = mn.find_minimal_implementation(base, candidates=[_impl("under", 0.9499, 10)])
    assert not res2.feasible


def test_fail_closed_infeasible_both_modes():
    base = _impl("base", 1.0, 1000)
    bad = _impl("bad", 0.5, 10)
    r = mn.find_minimal_implementation(base, candidates=[bad])
    assert r.feasible is False and r.minimal is None and r.compression_ratio is None
    assert r.to_dict()["minimal"] is None
    with pytest.raises(mn.NoFeasibleMinimalImplementationError):
        mn.find_minimal_implementation(base, candidates=[bad], fail_on_infeasible=True)
    with pytest.raises(mn.NoFeasibleMinimalImplementationError):
        mn.find_minimal_implementation(base, candidates=[], fail_on_infeasible=True)
    # Mode B: even the baseline configuration fails retention
    ev = {"params": mn.AxisEvaluator([100, 500, 1000], lambda v, cfg: 0.1)}
    rb = mn.find_minimal_implementation(base, axis_evaluators=ev)
    assert not rb.feasible and rb.minimal is None
    with pytest.raises(mn.NoFeasibleMinimalImplementationError):
        mn.find_minimal_implementation(base, axis_evaluators=ev, fail_on_infeasible=True)


def test_baseline_score_guard_and_argument_validation():
    with pytest.raises(ValueError):
        mn.find_minimal_implementation(_impl(score=0.0), candidates=[_impl()])
    with pytest.raises(ValueError):
        mn.find_minimal_implementation(_impl(score=-1.0), candidates=[_impl()])
    base = _impl()
    for kw in ({"min_retention_ratio": 0.0}, {"min_retention_ratio": 1.1}, {"primary_axis": "bogus"},
               {"axis_weights": {"bogus": 1.0}}, {"axis_weights": {"params": -1.0}}):
        with pytest.raises(ValueError):
            mn.find_minimal_implementation(base, candidates=[base], **kw)
    with pytest.raises(ValueError):
        mn.find_minimal_implementation(base)
    with pytest.raises(ValueError):
        mn.find_minimal_implementation(
            base, candidates=[base], axis_evaluators={"params": mn.AxisEvaluator([1], lambda v, c: 1)})


def test_mode_b_coordinate_descent_with_logn_queries_and_prereq_pruning():
    base = _impl("base", 1.0, 10_000, 64, 32, 8, 4096.0, 100.0, ("tok", "sched", "cache"))
    needs = {"params": 2_000, "rank": 8, "heads": 4, "experts": 2, "flops": 512.0, "latency_ms": 20.0}
    calls = {k: 0 for k in list(needs) + ["prerequisites"]}

    def make(axis):
        def f(v, cfg):
            calls[axis] += 1
            ok = all((cfg[a] if a != axis else v) >= needs[a] for a in needs)
            ok = ok and "tok" in cfg["prerequisites"]
            return 1.0 if ok else 0.4
        return f

    grids = {
        "params": list(range(1000, 10_001, 1000)),
        "rank": [1, 2, 4, 8, 16, 32, 64],
        "heads": list(range(1, 33)),
        "experts": list(range(1, 9)),
        "flops": [2.0**i for i in range(0, 13)],
        "latency_ms": [5.0, 10.0, 20.0, 40.0, 80.0, 100.0],
    }
    specs = {a: mn.AxisEvaluator(g, make(a)) for a, g in grids.items()}

    def prereq_eval(subset, cfg):
        calls["prerequisites"] += 1
        return 1.0 if "tok" in subset else 0.4

    specs["prerequisites"] = mn.AxisEvaluator((), prereq_eval)
    res = mn.find_minimal_implementation(base, axis_evaluators=specs)
    m = res.minimal
    assert res.feasible
    assert (m.params, m.rank, m.heads, m.experts, m.flops, m.latency_ms) == (
        2000, 8, 4, 2, 512.0, 20.0)
    assert m.required_prerequisites == ("tok",)  # sched, cache pruned; tok is causal -> kept
    assert res.retained_score >= 0.95 and res.mode == "search"
    # O(log N) per axis per sweep: far fewer probes than exhaustive grid sizes
    assert calls["heads"] <= 2 * (math.ceil(math.log2(32)) + 1)
    assert res.compression_ratio == pytest.approx(5.0)
    assert res.axis_reduction_pct["prerequisites"] == pytest.approx(100 * 2 / 3)
    assert res.evaluations == len([t for t in res.search_trace]) and res.search_trace


def test_mode_b_via_candidate_evaluator_and_grids():
    base = _impl("base", 1.0, 1000, 16, 8, 2, 100.0, 10.0, ("a", "b"))

    def evaluate(cfg):
        return 1.0 if cfg["params"] >= 250 and cfg["rank"] >= 4 and "a" in cfg["prerequisites"] else 0.2

    res = mn.find_minimal_implementation(
        base, candidate_evaluator=evaluate,
        axis_grids={"params": [100, 250, 500, 1000], "rank": [1, 2, 4, 8, 16]})
    assert res.feasible
    assert res.minimal.params == 250 and res.minimal.rank == 4
    assert res.minimal.required_prerequisites == ("a",)
    assert res.minimal.heads == 8 and res.minimal.experts == 2  # un-searched axes unchanged
    with pytest.raises(ValueError):
        mn.find_minimal_implementation(base, candidate_evaluator=evaluate)


def test_mode_b_interacting_axes_converge_over_rounds():
    base = _impl("base", 1.0, 1000, 16, 8, 2, 100.0, 10.0)

    # constraint couples axes: params * rank >= 2000 (needs several sweeps to settle)
    def evaluate(cfg):
        return 1.0 if cfg["params"] * cfg["rank"] >= 2000 else 0.1

    res = mn.find_minimal_implementation(
        base, candidate_evaluator=evaluate,
        axis_grids={"params": [50, 100, 250, 500, 1000], "rank": [1, 2, 4, 8, 16]})
    assert res.feasible
    assert res.minimal.params * res.minimal.rank >= 2000
    assert res.minimal.params * res.minimal.rank < base.params * base.rank


def test_minimality_metrics_alias():
    assert mn.MinimalityMetrics is mn.MinimalityResult


# =========================================================================== #
# cross-cutting: ET timestamps, standalone import, optional spine
# =========================================================================== #
def _all_reports():
    out = []
    w = _matrix(9)
    out.append(rec.svd_low_rank_reconstruct(w, rank=2).to_dict(include_arrays=False))
    out.append(rec.compare_reconstructions(_six()).to_dict())
    out.append(fus.ties_merge([np.ones(4), -np.ones(4)]).to_dict())
    out.append(fus.dare_merge([np.ones(4)]).to_dict())
    out.append(fus.validate_fusion_gain(DM("f", 1.0, 0.0), [DM("a", 0.5, 0.1)]).to_dict())
    out.append(fus.validate_fusion_gain(DM("f", 1.0, 0.0), []).to_dict())
    out.append(fus.fuse_capabilities(GM.RUNTIME, [{"id": "a", "cost_usd": 1.0}]).to_dict())
    out.append(itf.compute_cosine_interference_matrix({"a": np.ones(3), "b": -np.ones(3)}).to_dict())
    out.append(itf.evaluate_task_degradation({"a": True}, {"a": False}).to_dict())
    m = _matrix_with(_prof("a", delta=np.ones(3)), _prof("b", delta=-np.ones(3)))
    out.append(m.check_merge_allowed(["a", "b"]).to_dict())
    g = _graph()
    out.append(g.resolve_install_plan(["calculus"]).to_dict())
    out.append(g.audit_missing_prerequisites().to_dict())
    out.append(dep.verify_causal_prerequisite("c", "p", baseline_score=1.0, ablated_score=0.0).to_dict())
    base = _impl("base", 1.0, 1000)
    out.append(mn.find_minimal_implementation(base, candidates=[_impl("s", 0.97, 100)]).to_dict())
    out.append(mn.binary_search_minimal_axis("a", [1, 2], lambda v: 1.0, 1.0).to_dict())
    return out


def _collect_ts(obj, acc):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith("timestamp") and isinstance(v, str):
                acc.append(v)
            _collect_ts(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_ts(v, acc)


def test_every_report_has_et_timestamp_and_never_utc():
    reports = _all_reports()
    for rep in reports:
        json.dumps(rep)  # JSON-serialisable
        stamps: list[str] = []
        _collect_ts(rep, stamps)
        assert stamps, f"report without timestamp: {list(rep)}"
        for ts in stamps:
            assert ET_RE.match(ts), ts
        blob = json.dumps(rep)
        assert "UTC" not in blob
        assert not re.search(r"\d{2}:\d{2}:\d{2}(\.\d+)?Z", blob)
        assert not re.search(r"\+00:?00", blob)


def test_source_files_never_use_utc_clocks():
    import inspect
    banned = re.compile(r"timezone\.utc|utcnow|utcfromtimestamp|datetime\.UTC|ZoneInfo\(['\"]UTC['\"]\)"
                        r"|isoformat\(|strftime\(['\"][^'\"]*Z['\"]\)")
    for name in MODULES:
        src = inspect.getsource(importlib.import_module(f"tools.cere_intelligence.subsystems.{name}"))
        assert not banned.search(src), name
        assert 'ZoneInfo("America/New_York")' in src and "%Y-%m-%d %H:%M:%S %Z" in src


def test_dataclass_timestamps_are_et():
    w = _matrix(4)
    assert ET_RE.match(rec.svd_low_rank_reconstruct(w, rank=1).timestamp_et)
    assert ET_RE.match(fus.ties_merge([np.ones(2)]).timestamp_et)
    assert ET_RE.match(fus.dare_merge([np.ones(2)]).timestamp_et)
    assert ET_RE.match(_graph().audit_missing_prerequisites().timestamp_et)


def test_standalone_namespace_import_works_without_init_or_spine():
    pkg = importlib.import_module("tools.cere_intelligence.subsystems")
    for name in MODULES:
        mod = importlib.import_module(f"tools.cere_intelligence.subsystems.{name}")
        assert hasattr(mod, "_spine")
        assert mod.SUBSYSTEM_ID.startswith("cere/")
    # either a pure namespace package (standalone) or a regular one once __init__ lands
    assert pkg is not None
    if getattr(pkg, "__file__", None) is None:
        assert list(pkg.__path__)


def test_spine_hook_is_optional_and_receives_events_when_present(monkeypatch):
    events = []
    fake = types.SimpleNamespace(emit_event=lambda kind, payload: events.append((kind, payload)))
    # standalone: no spine -> _emit is a clean no-op
    monkeypatch.setattr(rec, "_spine", None)
    assert rec._emit("x", {}) is False
    # with a spine providing emit_event: delivered, payload carries ET timestamp
    monkeypatch.setattr(rec, "_spine", fake)
    monkeypatch.setattr(fus, "_spine", fake)
    monkeypatch.setattr(itf, "_spine", fake)
    monkeypatch.setattr(dep, "_spine", fake)
    monkeypatch.setattr(mn, "_spine", fake)
    rec.svd_low_rank_reconstruct(_matrix(shape=(3, 3)), rank=1)
    fus.validate_fusion_gain(DM("f", 1.0, 0.0), [DM("a", 0.5, 0.1)])
    itf.evaluate_task_degradation({"a": True}, {"a": True})
    _graph().resolve_install_plan(["arith"])
    mn.find_minimal_implementation(_impl(), candidates=[_impl("s", 0.9, 10)])
    kinds = {k for k, _ in events}
    assert {"cere/reconstruct.svd", "cere/fusion.gain_gate", "cere/interference.task_degradation",
            "cere/dependencies.plan", "cere/minimality.result"} <= kinds
    assert all(ET_RE.match(p["timestamp_et"]) for _, p in events if "timestamp_et" in p)
    # a raising spine must never break the subsystem (best-effort emission)
    def boom(kind, payload):
        raise RuntimeError("spine down")
    monkeypatch.setattr(rec, "_spine", types.SimpleNamespace(emit_event=boom))
    assert rec.svd_low_rank_reconstruct(_matrix(shape=(3, 3)), rank=1).rank == 1
