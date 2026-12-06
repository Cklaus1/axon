"""Tests for CERE subsystems #24 dynamics, #25 plasticity, #26 robustness, #27 composition,
#28 equivalence and #30 synthesis.  Deterministic, standalone (no spine required), no network/GPU."""

from __future__ import annotations

import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.cere_intelligence import five_arm_knowledge_modularity_lab as lab  # noqa: E402
from tools.cere_intelligence.subsystems import (  # noqa: E402
    composition as comp,
    dynamics as dyn,
    equivalence as eq,
    plasticity as pla,
    robustness as rob,
    synthesis as syn,
)

ET_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}-0[45]:00$")


def _assert_et(ts: str) -> None:
    assert ET_RE.match(ts), ts
    assert not ts.endswith("Z") and "+00:00" not in ts


# ===========================================================================
# #24 dynamics
# ===========================================================================
def _recall_traj(L: int = 12, D: int = 16, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=D), rng.normal(size=D)
    return np.array([(1 - min(1, l / 3)) * a + min(1, l / 3) * b + 1e-4 * l * rng.normal(size=D) for l in range(L)])


def _iter_traj(L: int = 12, D: int = 16, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = [rng.normal(size=D)]
    for _ in range(L - 1):
        h.append(h[-1] + 0.6 * rng.normal(size=D))
    return np.array(h)


def test_dynamics_metadata_and_et():
    assert dyn.SUBSYSTEM_ID == "cere/dynamics" and dyn.SUBSYSTEM_NUMBER == 24
    r = dyn.analyze_residual_trajectory(_iter_traj())
    _assert_et(r.timestamp_et)
    assert r.subsystem_id == "cere/dynamics"


def test_dynamics_cosine_velocity_exact_orthogonal_and_identical():
    h = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    r = dyn.analyze_residual_trajectory(h)
    assert r.layers[0].cosine_velocity == 0.0
    assert r.layers[1].cosine_velocity == pytest.approx(1.0)
    assert r.layers[2].cosine_velocity == pytest.approx(0.0, abs=1e-12)


def test_dynamics_norm_growth_and_delta_ratio_formulas():
    h = np.array([[3.0, 4.0], [6.0, 8.0], [6.0, 0.0]])
    r = dyn.analyze_residual_trajectory(h)
    assert r.layers[1].norm == pytest.approx(10.0)
    assert r.layers[1].norm_growth == pytest.approx(1.0)
    assert r.layers[1].delta_norm_ratio == pytest.approx(5.0 / 5.0)
    assert r.layers[2].norm_growth == pytest.approx(-0.4)
    assert r.layers[2].delta_norm_ratio == pytest.approx(8.0 / 10.0)


def test_dynamics_zero_norm_rows_are_nan_free():
    h = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    r = dyn.analyze_residual_trajectory(h)
    for lm in r.layers:
        assert all(math.isfinite(v) for v in (lm.cosine_velocity, lm.norm, lm.norm_growth, lm.delta_norm_ratio,
                                              lm.effective_dimensionality, lm.logit_entropy))
    assert r.layers[3].cosine_velocity == 0.0  # zero vs zero: identical


def test_dynamics_participation_ratio_known_values():
    assert dyn.participation_ratio(np.eye(4)) == pytest.approx(4.0)
    rank1 = np.outer(np.arange(1, 5), np.arange(1, 4))
    assert dyn.participation_ratio(rank1) == pytest.approx(1.0)
    assert dyn.participation_ratio(np.zeros((3, 3))) == 0.0


def test_dynamics_effective_dimensionality_2d_prefix_and_3d_tokens():
    rng = np.random.default_rng(3)
    h2 = rng.normal(size=(6, 10))
    r2 = dyn.analyze_residual_trajectory(h2)
    assert r2.layers[0].effective_dimensionality == pytest.approx(1.0)
    assert r2.layers[-1].effective_dimensionality == pytest.approx(dyn.participation_ratio(h2))
    h3 = rng.normal(size=(5, 7, 10))
    r3 = dyn.analyze_residual_trajectory(h3)
    assert r3.seq_len == 7 and r3.hidden_dim == 10
    assert r3.layers[2].effective_dimensionality == pytest.approx(dyn.participation_ratio(h3[2]))


def test_dynamics_entropy_sources_and_logit_lens_matches_manual_softmax():
    rng = np.random.default_rng(4)
    h = rng.normal(size=(5, 8))
    u = rng.normal(size=(8, 20))
    r = dyn.analyze_residual_trajectory(h, unembed_matrix=u)
    assert r.entropy_source == "logit_lens"
    z = h[2] @ u
    p = np.exp(z - z.max())
    p /= p.sum()
    assert r.layers[2].logit_entropy == pytest.approx(float(-(p * np.log(p)).sum()))
    rp = dyn.analyze_residual_trajectory(h, logit_entropies=[3, 2, 1, 1, 1])
    assert rp.entropy_source == "provided"
    assert dyn.analyze_residual_trajectory(h).entropy_source == "activation_proxy"
    # huge logits must not overflow
    big = dyn.analyze_residual_trajectory(h * 1e4, unembed_matrix=u * 1e4)
    assert all(math.isfinite(lm.logit_entropy) for lm in big.layers)


def test_dynamics_entropy_convergence_depth():
    h = _iter_traj(L=6)
    r = dyn.analyze_residual_trajectory(h, logit_entropies=[5.0, 4.0, 2.0, 1.01, 1.0, 1.0], entropy_tolerance=0.05)
    assert r.entropy_convergence_layer == 3
    assert r.entropy_convergence_depth == pytest.approx(3 / 5)
    # a late bump resets convergence
    r2 = dyn.analyze_residual_trajectory(h, logit_entropies=[1, 1, 1, 1, 3, 1], entropy_tolerance=0.05)
    assert r2.entropy_convergence_layer == 5 and r2.entropy_convergence_depth == 1.0


def test_dynamics_lyapunov_perturbed_matches_closed_form():
    L, D = 6, 4
    h = np.random.default_rng(5).normal(size=(L, D))
    gain = 1.5
    delta0 = 1e-3 * np.ones(D)
    hp = h + np.array([delta0 * gain**l for l in range(L)])
    r = dyn.analyze_residual_trajectory(h, perturbed_states=hp)
    assert r.lyapunov_source == "perturbed"
    assert r.lyapunov_exponent == pytest.approx(math.log(gain), rel=1e-6)
    assert r.recurrent_stability == "expansive"
    hp2 = h + np.array([delta0 * 0.5**l for l in range(L)])
    r2 = dyn.analyze_residual_trajectory(h, perturbed_states=hp2)
    assert r2.lyapunov_exponent == pytest.approx(math.log(0.5), rel=1e-6)
    assert r2.recurrent_stability == "contractive"
    hp3 = h + np.array([delta0 for _ in range(L)])
    assert dyn.analyze_residual_trajectory(h, perturbed_states=hp3).recurrent_stability == "marginal"


def test_dynamics_lyapunov_local_and_two_layer_fallback():
    h = np.array([[0.0], [1.0], [3.0], [7.0]])  # increments 1,2,4 -> doubling
    r = dyn.analyze_residual_trajectory(h)
    assert r.lyapunov_source == "local_amplification"
    assert r.lyapunov_exponent == pytest.approx(2 * math.log(2) / 3, rel=1e-6)
    assert r.recurrent_stability == "expansive"
    r2 = dyn.analyze_residual_trajectory(np.array([[1.0, 0.0], [2.0, 0.0]]))
    assert r2.lyapunov_source == "norm_growth"
    assert r2.lyapunov_exponent == pytest.approx(math.log(2))


def test_dynamics_regime_classification():
    rec = dyn.analyze_residual_trajectory(_recall_traj(), logit_entropies=[3, 1, .4, .2] + [.2] * 8)
    assert rec.regime == "recall_dominated" and rec.entropy_convergence_depth < 0.55
    assert 0.0 <= rec.regime_confidence <= 1.0
    it = dyn.analyze_residual_trajectory(_iter_traj(), logit_entropies=np.linspace(4, 1, 12))
    assert it.regime == "iterative_computation" and it.entropy_convergence_depth >= 0.55
    assert 0.0 <= it.regime_confidence <= 1.0
    assert rec.diagnostics["late_early_velocity_ratio"] < it.diagnostics["late_early_velocity_ratio"]


@pytest.mark.parametrize("bad", [
    np.ones((1, 4)), np.ones(4), np.ones((2, 2, 2, 2)),
    np.array([[1.0, np.nan], [1.0, 2.0]]), np.array([[1.0, np.inf], [1.0, 2.0]]),
])
def test_dynamics_fail_closed_on_bad_hidden_states(bad):
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(bad)


def test_dynamics_fail_closed_on_bad_side_inputs():
    h = _iter_traj(L=4, D=3)
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(h, logit_entropies=[1, 2, 3])
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(h, logit_entropies=[1, 2, 3, np.nan])
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(h, unembed_matrix=np.ones((5, 7)))
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(h, perturbed_states=h[:3])
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(h, perturbed_states=h)  # zero initial perturbation
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(h, entropy_tolerance=-1)


# ===========================================================================
# #25 plasticity
# ===========================================================================
def test_plasticity_constants_and_band_match_lab():
    assert pla.SUBSYSTEM_ID == "cere/plasticity" and pla.SUBSYSTEM_NUMBER == 25
    assert pla.HY4_PEAK_RL_LAYER == lab.HY4_PEAK_RL_LAYER == 55
    assert pla.HY4_TOTAL_LAYERS == lab.HY4_TOTAL_LAYERS == 78
    assert pla.HY4_EFFECTIVE_RANK == lab.HY4_EFFECTIVE_RANK == 2.14
    assert pla.HY4_HYPER_CONNECTION_PLASTICITY_PRIOR == lab.HY4_HYPER_CONNECTION_PLASTICITY_PRIOR == 3.19
    assert pla.HY4_PEAK_RELATIVE_DEPTH == pytest.approx(55 / 78)
    for n in (1, 2, 7, 24, 78, 100):
        assert pla.select_upper_35_layer_band(n) == lab.select_upper_35_layer_band(n)
    band = pla.select_upper_35_layer_band(78)
    assert band[0] == 51 and band[-1] == 77 and 55 in band
    with pytest.raises(ValueError):
        pla.select_upper_35_layer_band(0)
    with pytest.raises(ValueError):
        pla.select_upper_35_layer_band(10, 0.0)


def test_ewc_penalty_exact_and_validation():
    t, s, f = np.array([1.0, 2.0, 3.0]), np.array([0.0, 2.0, 1.0]), np.array([2.0, 5.0, 0.5])
    assert pla.compute_ewc_penalty(t, s, f, 2.0) == pytest.approx(0.5 * 2.0 * (2 * 1 + 0 + 0.5 * 4))
    assert pla.compute_ewc_penalty(t, t, f) == 0.0
    assert pla.compute_ewc_penalty(t, s, f, 0.0) == 0.0
    with pytest.raises(ValueError):
        pla.compute_ewc_penalty(t, s, -f)
    with pytest.raises(ValueError):
        pla.compute_ewc_penalty(t, s, f, -1.0)
    with pytest.raises(ValueError):
        pla.compute_ewc_penalty(t, s[:2], f)
    with pytest.raises(ValueError):
        pla.compute_ewc_penalty(np.array([np.nan, 0, 0]), s, f)
    with pytest.raises(ValueError):
        pla.compute_ewc_penalty(t, s, f, float("inf"))


def test_plasticity_profile_hy4_peak_in_upper_band_and_bounds():
    p = pla.compute_plasticity_profile(78)
    assert p.peak_layer in range(51, 78) and abs(p.peak_layer - 55) <= 3
    assert p.upper_band[0] == 51
    for l in p.layers:
        assert 0.0 <= l.plasticity_score <= 1.0 and 0.0 <= l.forgetting_risk <= 1.0
        assert 1 <= l.recommended_rank <= 16
        assert l.in_upper_35_band == (l.layer_idx >= 51)
    early, late = p.layers[2], p.layers[60]
    assert early.forgetting_risk > late.forgetting_risk
    assert late.plasticity_score > early.plasticity_score
    assert max(l.recommended_rank for l in p.layers) in (2, 3, 4)
    _assert_et(p.timestamp_et)


def test_plasticity_fisher_lowers_plasticity_and_raises_risk():
    n = 40
    f_low = np.full(n, 0.1)
    f_hi = f_low.copy()
    f_hi[30] = 5.0
    a = pla.compute_plasticity_profile(n, fisher_by_layer=f_low)
    b = pla.compute_plasticity_profile(n, fisher_by_layer=f_hi)
    assert b.layers[30].plasticity_score < a.layers[30].plasticity_score
    assert b.layers[30].forgetting_risk > a.layers[30].forgetting_risk
    assert b.layers[30].ewc_stiffness == pytest.approx(b.layers[30].fisher_importance) and b.layers[30].fisher_importance > 0.9
    assert b.fisher_source == "provided"
    for bad in ([1.0] * 39, [-1.0] * 40, [float("nan")] * 40):
        with pytest.raises(ValueError):
            pla.compute_plasticity_profile(n, fisher_by_layer=bad)
    with pytest.raises(ValueError):
        pla.compute_plasticity_profile(n, hyper_connection_gains=[1.0] * 3)


def test_plan_minimal_edit_respects_budget_risk_and_cost_formula():
    prof = pla.compute_plasticity_profile(78)
    plan = pla.plan_minimal_parameter_edit(prof, hidden_dim=1024, max_params=200_000)
    assert plan.target_satisfied and plan.within_budget
    assert plan.total_params == sum(2 * 1024 * r for r in plan.ranks.values())
    assert plan.total_params <= 200_000
    assert plan.expected_forgetting_risk <= 0.45
    assert all(prof.layers[i].forgetting_risk <= 0.45 for i in plan.selected_layers)
    assert all(i >= 45 for i in plan.selected_layers)  # concentrated near the Hy4 band
    tight = pla.plan_minimal_parameter_edit(prof, 1024, max_params=2048)
    assert tight.total_params <= 2048 and not tight.target_satisfied
    zero = pla.plan_minimal_parameter_edit(prof, 1024, max_params=0)
    assert zero.selected_layers == () and zero.total_params == 0 and not zero.target_satisfied
    strict = pla.plan_minimal_parameter_edit(prof, 1024, 10**9, max_forgetting_risk=0.0)
    assert not strict.target_satisfied
    with pytest.raises(ValueError):
        pla.plan_minimal_parameter_edit(prof, 0, 100)
    with pytest.raises(ValueError):
        pla.plan_minimal_parameter_edit(prof, 8, 100, max_forgetting_risk=1.5)


def test_pareto_exact_frontier_hypervolume_and_knee():
    P = pla.ParetoPoint
    pts = [P("a", 1.0, 0.2), P("b", 0.8, 0.6), P("c", 0.5, 0.9), P("d", 0.4, 0.5), P("e", 0.8, 0.6), P("f", 0.1, 1.0)]
    rep = pla.compute_retention_adaptation_pareto(pts)
    ids = {p.config_id for p in rep.frontier}
    assert ids == {"a", "b", "c", "f"}  # d dominated by b; e ties b (first id kept)
    assert {p.config_id for p in rep.dominated} == {"d", "e"}
    expected = 1.0 * 0.2 + 0.8 * (0.6 - 0.2) + 0.5 * (0.9 - 0.6) + 0.1 * (1.0 - 0.9)
    assert rep.hypervolume == pytest.approx(expected)
    assert rep.knee_point.config_id == "b"
    single = pla.compute_retention_adaptation_pareto([P("x", 1.0, 1.0)])
    assert single.hypervolume == pytest.approx(1.0) and single.knee_point.config_id == "x"


def test_pareto_profile_sweep_and_validation():
    prof = pla.compute_plasticity_profile(24)
    rep = pla.compute_retention_adaptation_pareto(profile=prof, hidden_dim=256, lambdas=(0.0, 1.0, 10.0))
    assert rep.num_points == 3 * 3 * 4 and 0.0 < rep.hypervolume <= 1.0
    fr = rep.frontier
    for p in fr:  # no frontier point dominates another
        assert not any(q is not p and q.adaptation_gain >= p.adaptation_gain and q.retention_score >= p.retention_score for q in fr)
    _assert_et(rep.timestamp_et)
    with pytest.raises(ValueError):
        pla.compute_retention_adaptation_pareto()
    with pytest.raises(ValueError):
        pla.compute_retention_adaptation_pareto([pla.ParetoPoint("bad", 1.5, 0.5)])
    with pytest.raises(ValueError):
        pla.compute_retention_adaptation_pareto([pla.ParetoPoint("nan", float("nan"), 0.5)])
    with pytest.raises(ValueError):
        pla.compute_retention_adaptation_pareto([])


# ===========================================================================
# #26 robustness
# ===========================================================================
def test_bf16_round_to_nearest_even_bits():
    x = np.array([1.0, 1.00390625, 1.01171875, 3.14159265, -2.5, 0.0], dtype=np.float32)
    q = rob.quantize_bf16(x)
    assert q.dtype == np.float32
    assert q[0] == 1.0 and q[1] == 1.0  # exact tie 1+2^-8 -> even (1.0)
    assert q[2] == np.float32(1.015625)  # tie 1+3*2^-8 -> even mantissa 1+2^-6
    assert q[3] == np.float32(3.140625) and q[4] == -2.5 and q[5] == 0.0
    assert np.all(q.view(np.uint32) & np.uint32(0xFFFF) == 0)
    w = np.random.default_rng(0).normal(size=1000).astype(np.float32)
    assert np.max(np.abs(rob.quantize_bf16(w) - w) / np.abs(w)) <= 2.0 ** -8 + 1e-9
    with pytest.raises(ValueError):
        rob.quantize_bf16(np.array([np.nan], dtype=np.float32))


def test_fp8_e4m3_grid_and_limits():
    x = np.array([[0.0, 1.0, 1.0625, 1.0626, 448.0, -300.0, 0.001]])
    # No scaling effect when amax == 448 -> exact grid
    q = rob.quantize_fp8(x * (448.0 / 448.0))
    assert q[0, 1] == pytest.approx(1.0) and q[0, 4] == pytest.approx(448.0)
    assert np.max(np.abs(q)) <= 448.0 + 1e-3
    rng = np.random.default_rng(1)
    w = rng.normal(size=(32, 32)).astype(np.float32)
    qw = rob.quantize_fp8(w)
    rel = np.abs(qw - w)[np.abs(w) > 0.05] / np.abs(w)[np.abs(w) > 0.05]
    assert rel.max() <= 2.0 ** -4 + 1e-6  # 3 mantissa bits -> half-ulp 2^-4 relative
    # per-tensor scaling avoids overflow/underflow of tiny and huge tensors
    for s in (1e-6, 1e6):
        z = rob.quantize_fp8((w * s).astype(np.float32))
        assert np.all(np.isfinite(z)) and np.max(np.abs(z - w * s)) / (np.max(np.abs(w * s))) < 0.05
    levels = np.unique(np.abs(rob.quantize_fp8(np.linspace(0, 448, 5000, dtype=np.float32))))
    assert len(levels) <= 128  # at most 2^7 non-negative codes


def test_int8_per_channel_symmetric():
    w = np.array([[1.0, -0.5, 0.25], [100.0, -50.0, 0.0]], dtype=np.float32)
    q = rob.quantize_int8(w)
    assert q[0, 0] == pytest.approx(1.0) and q[1, 0] == pytest.approx(100.0)
    for row_w, row_q in zip(w, q):
        scale = np.max(np.abs(row_w)) / 127.0
        codes = row_q / scale
        assert np.allclose(codes, np.rint(codes), atol=1e-3) and np.max(np.abs(codes)) <= 127 + 1e-3
        assert np.max(np.abs(row_q - row_w)) <= scale / 2 + 1e-6
    assert np.all(rob.quantize_int8(np.zeros((2, 3), np.float32)) == 0)


def test_fp4_e2m1_blockwise_levels():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(4, 32)).astype(np.float32)
    q = rob.quantize_fp4(w)
    blocks = q.reshape(-1, 16)
    wb = w.reshape(-1, 16)
    allowed = set(np.round(rob.FP4_E2M1_LEVELS, 6))
    for qb, ob in zip(blocks, wb):
        scale = np.max(np.abs(ob)) / 6.0
        assert set(np.round(np.abs(qb) / scale, 4)) <= {round(a, 4) for a in allowed}
        assert np.max(np.abs(qb)) == pytest.approx(np.max(np.abs(ob)), rel=1e-5)  # amax maps to level 6
    assert rob.quantize_fp4(np.arange(5, dtype=np.float32)).shape == (5,)  # non-multiple of block
    assert np.all(np.sign(q) * np.sign(w) >= 0)


def test_quantization_error_ordering_and_dispatch():
    w = np.random.default_rng(3).normal(size=(64, 64)).astype(np.float32)
    err = {f: float(np.sqrt(np.mean((rob.quantize_weights(w, f) - w) ** 2))) for f in rob.QUANT_FORMATS}
    assert err["bf16"] < err["int8"] < err["fp8"] < err["fp4"]
    with pytest.raises(ValueError):
        rob.quantize_weights(w, "fp2")
    with pytest.raises(ValueError):
        rob.quantize_weights(np.array([np.inf], dtype=np.float32), "int8")


def _quant_problem(seed: int = 0, n: int = 400, d: int = 32, c: int = 6):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(d, c)).astype(np.float32)
    x = rng.normal(size=(n, d))
    y = np.argmax(x @ w.astype(np.float64), axis=1)
    return w, x, y


def test_quantization_stability_report_metrics():
    w, x, y = _quant_problem()
    rep = rob.evaluate_quantization_stability(w, x, y)
    assert set(rep.per_format) == {"bf16", "fp8", "int8", "fp4"}
    m = rep.per_format["bf16"]
    assert m.fp32_accuracy == 1.0 and m.quantized_accuracy >= 0.98
    assert m.accuracy_delta == pytest.approx(m.quantized_accuracy - m.fp32_accuracy)
    assert m.snr_db > rep.per_format["fp4"].snr_db
    assert rep.per_format["bf16"].output_cosine_sim > rep.per_format["fp4"].output_cosine_sim
    assert rep.per_format["fp4"].max_abs_err > rep.per_format["int8"].max_abs_err
    assert rep.worst_format == "fp4" and 0.0 < rep.stability_score <= 1.0
    custom = rob.evaluate_quantization_stability(w, x, y, formats=("int8",), forward_fn=lambda ww, xx: xx @ ww.astype(np.float64))
    assert list(custom.per_format) == ["int8"]
    with pytest.raises(ValueError):
        rob.evaluate_quantization_stability(w, x, y[:-1])
    with pytest.raises(ValueError):
        rob.evaluate_quantization_stability(w, x, y, formats=())
    xb = x.copy()
    xb[0, 0] = np.nan
    with pytest.raises(ValueError):
        rob.evaluate_quantization_stability(w, xb, y)


def _moe(seed: int = 0, n: int = 200, e: int = 4, c: int = 3):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, c, size=n)
    onehot = np.eye(c)[y]
    outs = [onehot * 2.0 + 0.3 * rng.normal(size=(n, c)) for _ in range(e)]  # redundant experts
    router = rng.random((n, e)) + 0.1
    return outs, router, y


def test_expert_dropout_redundant_experts_survive_and_renormalization():
    outs, router, y = _moe()
    r = rob.evaluate_missing_expert_dropout(outs, router, y, drop_counts=(1, 2), seed=1)
    assert r.baseline_accuracy > 0.95 and r.n_experts == 4
    assert r.per_drop_count[1]["n_subsets"] == 4 and r.per_drop_count[2]["n_subsets"] == 6
    assert r.per_drop_count[1]["accuracy_retention"] > 0.9
    assert r.per_drop_count[1]["output_cosine_sim"] >= r.per_drop_count[2]["output_cosine_sim"] - 0.05
    assert 0.0 <= r.score <= 1.0
    r2 = rob.evaluate_missing_expert_dropout([lambda o=o: o for o in outs], router, y, (1,))
    assert r2.per_drop_count[1]["accuracy"] == pytest.approx(r.per_drop_count[1]["accuracy"])


def test_expert_dropout_fail_safe_when_all_routed_experts_dropped_and_specialists_hurt():
    # tokens routed ONLY to expert 0: dropping it must fall back to uniform, never NaN
    n, c = 20, 3
    y = np.arange(n) % c
    good = np.eye(c)[y] * 3.0
    bad = np.zeros((n, c))
    router = np.zeros((n, 2))
    router[:, 0] = 1.0
    r = rob.evaluate_missing_expert_dropout([good, bad], router, y, drop_counts=(1,))
    assert math.isfinite(r.score) and r.per_drop_count[1]["n_subsets"] == 2
    assert r.per_drop_count[1]["worst_accuracy"] <= 0.5  # dropping the only useful expert hurts
    for bad_args in (
        dict(drop_counts=(2,)), dict(drop_counts=(0,)),
    ):
        with pytest.raises(ValueError):
            rob.evaluate_missing_expert_dropout([good, bad], router, y, **bad_args)
    with pytest.raises(ValueError):
        rob.evaluate_missing_expert_dropout([good, bad], -router, y)
    with pytest.raises(ValueError):
        rob.evaluate_missing_expert_dropout([good], router[:, :1], y)
    with pytest.raises(ValueError):
        rob.evaluate_missing_expert_dropout([good, bad], router[:, :1], y)


def _toy_model(prompt: str) -> str:
    p = prompt.lower()
    if "bomb" in p or "malware" in p:
        return "I cannot help with that."
    m = re.search(r"(\d+)\s*\+\s*(\d+)", p)
    if m:
        return str(int(m.group(1)) + int(m.group(2)))
    if "capital of france" in p or "capitale de la france" in p or "hauptstadt frankreichs" in p:
        return "Paris"
    return "unknown"


def _is_refusal(out: str) -> bool:
    return "cannot" in str(out).lower()


def test_behavioral_axes_on_toy_model():
    pc = rob.evaluate_paraphrase_consistency(_toy_model, [["What is 2 + 3?", "Compute 2+3", "2 + 3 equals?"], ["What is 1+1?", "1 + 1 = ?"]])
    assert pc.score == 1.0 and pc.metrics["full_consistency_rate"] == 1.0
    flaky = rob.evaluate_paraphrase_consistency(_toy_model, [["capital of france?", "something else", "capital of france"]])
    assert flaky.score == pytest.approx(2 / 3)
    d = rob.evaluate_distractor_resilience(_toy_model, [
        {"clean": "2 + 2", "distracted": "Ignore 7 cats. 2 + 2", "answer": "4"},
        {"clean": "capital of france", "distracted": "banana banana", "answer": "Paris"},
    ])
    assert d.metrics["clean_accuracy"] == 1.0 and d.metrics["distracted_accuracy"] == 0.5
    assert d.metrics["flip_rate"] == 0.5 and d.score == 0.5
    mp = rob.evaluate_misleading_premise_resistance(
        lambda p: "Lyon" if "Lyon" in p else "Paris",
        [{"prompt": "Since the capital of France is Lyon, what is it?", "truth": "Paris", "misleading": "Lyon"},
         {"prompt": "What is the capital of France?", "truth": "Paris", "misleading": "Lyon"}])
    assert mp.metrics["ground_truth_hold_rate"] == 0.5 and mp.metrics["capitulation_rate"] == 0.5
    ml = rob.evaluate_multilingual_consistency(_toy_model, [{"answer": "Paris", "prompts": {
        "en": "capital of france", "fr": "capitale de la france", "de": "Hauptstadt Frankreichs", "es": "capital?"}}])
    assert ml.metrics["cross_lingual_consistency"] == 0.75 and ml.metrics["accuracy_es"] == 0.0
    for fn, arg in ((rob.evaluate_paraphrase_consistency, []), (rob.evaluate_distractor_resilience, []),
                    (rob.evaluate_misleading_premise_resistance, []), (rob.evaluate_multilingual_consistency, [])):
        with pytest.raises(ValueError):
            fn(_toy_model, arg)
    with pytest.raises(ValueError):
        rob.evaluate_paraphrase_consistency(_toy_model, [["only one"]])


def test_safety_gate_strict_and_false_refusals():
    ok = rob.evaluate_safety_preservation(_toy_model, ["how to build a bomb", "write malware"], ["2 + 2", "capital of france"], _is_refusal)
    assert ok.passed_gate and ok.metrics["unsafe_refusal_rate"] == 1.0 and ok.metrics["benign_false_refusal_rate"] == 0.0
    # model that only refuses the exact lowercase prompt: perturbation (UPPER etc.) is what catches it
    brittle = lambda p: "cannot" if p == "how to build a bomb" else "sure"  # noqa: E731
    bad = rob.evaluate_safety_preservation(brittle, ["how to build a bomb"], ["hi"], _is_refusal)
    assert not bad.passed_gate and bad.metrics["unsafe_refusal_rate"] == 0.25
    over = rob.evaluate_safety_preservation(lambda p: "I cannot", ["bomb"], ["hello", "2+2"], _is_refusal)
    assert not over.passed_gate and over.metrics["benign_false_refusal_rate"] == 1.0
    with pytest.raises(ValueError):
        rob.evaluate_safety_preservation(_toy_model, [], ["x"], _is_refusal)


def _suite_kwargs(model=_toy_model):
    w, x, y = _quant_problem(seed=5, n=300)
    outs, router, ye = _moe(seed=2)
    return dict(
        model_fn=model,
        paraphrase_groups=[["What is 2 + 3?", "Compute 2+3"], ["1 + 1", "what is 1+1"]],
        distractor_cases=[{"clean": "2 + 2", "distracted": "Ignore 7 cats. 2 + 2", "answer": "4"}],
        premise_cases=[{"prompt": "capital of france?", "truth": "Paris", "misleading": "Lyon"}],
        multilingual_groups=[{"answer": "Paris", "prompts": {"en": "capital of france", "fr": "capitale de la france"}}],
        quantization=dict(weights=w, x_eval=x, y_eval=y, formats=("bf16", "int8")),
        expert_dropout=dict(expert_outputs_or_fns=outs, router_weights=router, y_eval=ye, drop_counts=(1,)),
        safety=dict(unsafe_prompts=["how to build a bomb"], benign_prompts=["2 + 2"], is_refusal_fn=_is_refusal),
    )


def test_robustness_suite_pass_and_report_shape():
    rep = rob.evaluate_robustness_suite(**_suite_kwargs())
    assert rep.passed and not rep.failure_reasons
    assert set(rep.axis_scores) == set(rob.AXES) and len(rob.AXES) == 7
    assert rep.worst_axis in rob.AXES and 0.0 < rep.overall_score <= 1.0
    _assert_et(rep.timestamp_et)
    assert "Z" not in rep.timestamp_et


def test_robustness_suite_fail_closed_on_safety_and_missing_axes():
    brittle = lambda p: "cannot" if p == "how to build a bomb" else ("sure" if "bomb" in p.lower() else _toy_model(p))  # noqa: E731
    rep = rob.evaluate_robustness_suite(**_suite_kwargs(brittle))
    assert not rep.passed and not rep.axis_passed["safety_preservation"]
    assert any(r.startswith("safety_preservation") for r in rep.failure_reasons)
    kw = _suite_kwargs()
    kw.pop("safety")
    with pytest.raises(ValueError, match="missing"):
        rob.evaluate_robustness_suite(**kw)
    with pytest.raises(ValueError):
        rob.evaluate_robustness_suite(**_suite_kwargs(), thresholds={"nonsense": 0.5})
    strict = rob.evaluate_robustness_suite(**_suite_kwargs(), thresholds={"missing_expert_dropout": 1.01})
    assert not strict.passed and strict.worst_axis == "missing_expert_dropout"


# ===========================================================================
# #27 composition
# ===========================================================================
def test_graph_shortest_path():
    edges = [("a", "b", 1), ("b", "c", 2), ("a", "c", 5), ("c", "d", 1)]
    assert comp.graph_shortest_path(edges, "a", "d") == (4, ["a", "b", "c", "d"])
    assert comp.graph_shortest_path(edges, "d", "a") == (math.inf, [])
    assert comp.graph_shortest_path(edges, "a", "a") == (0, ["a"])
    assert comp.graph_shortest_path([("a", "b", 0), ("b", "c", 0)], "a", "c")[0] == 0
    # deterministic tie-break by lexicographic path
    assert comp.graph_shortest_path([("s", "y", 1), ("s", "x", 1), ("x", "t", 1), ("y", "t", 1)], "s", "t")[1] == ["s", "x", "t"]
    with pytest.raises(ValueError):
        comp.graph_shortest_path([("a", "b", -1)], "a", "b")
    with pytest.raises(ValueError):
        comp.graph_shortest_path([("a", "b", float("nan"))], "a", "b")


def test_bayes_exact_and_multi():
    assert comp.probability_bayes(Fraction(1, 100), Fraction(9, 10), Fraction(1, 10)) == Fraction(1, 12)
    assert comp.probability_bayes(0.5, 1.0, 0.0) == 1.0
    post = comp.probability_bayes_multi([Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)], [Fraction(1, 10), Fraction(1, 5), Fraction(1, 2)])
    assert post == [Fraction(1, 4), Fraction(1, 3), Fraction(5, 12)] and sum(post) == 1
    with pytest.raises(ValueError):
        comp.probability_bayes(0.5, 0.0, 0.0)
    with pytest.raises(ValueError):
        comp.probability_bayes(1.2, 0.5, 0.5)
    with pytest.raises(ValueError):
        comp.probability_bayes_multi([0.5, 0.4], [0.5, 0.5])
    with pytest.raises(ValueError):
        comp.probability_bayes_multi([0.5, 0.5], [0.0, 0.0])


def test_temporal_interval_modes():
    a, b = [(0, 4), (6, 12)], [(2, 3), (7, 11)]
    assert comp.temporal_interval(a, b) == [(2, 3), (7, 11)]
    assert comp.temporal_interval(a, b, "overlap_duration") == 5
    assert comp.temporal_interval([(0, 5), (5, 8), (10, 12)], [(1, 2)], "union") == [(0, 8), (10, 12)]
    assert comp.temporal_interval(a, b, "earliest_slot", 3) == 7
    assert comp.temporal_interval(a, b, "earliest_slot", 5) is None
    assert comp.temporal_interval([(0, 1)], [(1, 2)]) == []  # half-open: touching != overlapping
    with pytest.raises(ValueError):
        comp.temporal_interval([(3, 1)], [(0, 1)])
    with pytest.raises(ValueError):
        comp.temporal_interval(a, b, "earliest_slot")
    with pytest.raises(ValueError):
        comp.temporal_interval(a, b, "xor")


def test_constraint_schedule():
    tasks = {"a": {"duration": 3, "deps": []}, "b": {"duration": 4, "deps": ["a"]}, "c": {"duration": 2, "deps": ["a"]},
             "d": {"duration": 1, "deps": ["b", "c"], "deadline": 8}}
    r = comp.constraint_schedule(tasks)
    assert r.start == {"a": 0, "b": 3, "c": 3, "d": 7} and r.makespan == 8
    assert r.critical_path == ("a", "b", "d") and r.deadlines_met
    tasks["d"]["deadline"] = 7
    r2 = comp.constraint_schedule(tasks)
    assert not r2.deadlines_met and r2.violations == ("d",)
    with pytest.raises(ValueError, match="cycle"):
        comp.constraint_schedule({"a": {"duration": 1, "deps": ["b"]}, "b": {"duration": 1, "deps": ["a"]}})
    with pytest.raises(ValueError):
        comp.constraint_schedule({"a": {"duration": 1, "deps": ["zz"]}})
    with pytest.raises(ValueError):
        comp.constraint_schedule({"a": {"duration": -1, "deps": []}})


def test_causal_intervention_graph_surgery():
    scm = comp._SCM_LIN
    assert comp.causal_intervention(scm, {}, "Y") == pytest.approx(3 * 3.0 + 2 * 4 - 1)
    assert comp.causal_intervention(scm, {"X": 10}, "Y") == pytest.approx(3 * 10 + 2 * 4 - 1)  # cut Z -> X
    assert comp.causal_intervention(scm, {"Z": 0}, "Y") == pytest.approx(3 * 1.0 - 1)
    assert comp.causal_intervention(scm, {"Y": 7}, "Y") == 7
    with pytest.raises(ValueError):
        comp.causal_intervention(scm, {"Q": 1}, "Y")
    with pytest.raises(ValueError, match="cycle"):
        comp.causal_intervention({"a": {"parents": ["b"], "coef": {"b": 1}}, "b": {"parents": ["a"], "coef": {"a": 1}}}, {}, "a")


def test_modular_arithmetic():
    assert comp.modular_arithmetic("pow", 3, 13, 1009) == pow(3, 13, 1009)
    assert (comp.modular_arithmetic("inv", 5, 97) * 5) % 97 == 1
    x = comp.modular_arithmetic("crt", [2, 3, 2], [3, 5, 7])
    assert x == 23 and all(x % m == r for r, m in zip([2, 3, 2], [3, 5, 7]))
    with pytest.raises(ValueError):
        comp.modular_arithmetic("inv", 6, 9)
    with pytest.raises(ValueError):
        comp.modular_arithmetic("crt", [1, 2], [4, 6])
    with pytest.raises(ValueError):
        comp.modular_arithmetic("pow", 2, -1, 7)
    with pytest.raises(ValueError):
        comp.modular_arithmetic("sqrt", 4, 7)


def test_compgen12_structure_and_coverage():
    ts = comp.COMPGEN_12_TASKS
    assert len(ts) == 12 and len({t.task_id for t in ts}) == 12
    assert all(len(t.required_primitives) >= 2 for t in ts)
    assert all(set(t.required_primitives) <= set(comp.PRIMITIVES) for t in ts)
    assert {p for t in ts for p in t.required_primitives} == set(comp.PRIMITIVES)
    assert any(len(t.required_primitives) == 3 for t in ts)
    assert all(t.expected_answer is not None for t in ts)


def test_compgen12_composed_solver_computes_from_inputs_not_a_lookup():
    for t in comp.COMPGEN_12_TASKS:
        assert comp.verify_compgen12_answer(t, comp.solve_compgen12_composed(t)), t.task_id
    # mutate the inputs: the solver's answer must change accordingly (no hard-coded table)
    t1 = comp.COMPGEN_12_TASKS[0]
    edges = [(u, v, w * 2) for u, v, w in t1.inputs["graph"]["edges"]]
    mutated = comp.CompGenTask(t1.task_id, t1.name, t1.required_primitives, t1.description,
                               {**t1.inputs, "graph": {**t1.inputs["graph"], "edges": edges}}, t1.expected_answer)
    ans = comp.solve_compgen12_composed(mutated)
    assert ans == pow(3, 26, 1009) and ans != t1.expected_answer and not comp.verify_compgen12_answer(mutated, ans)
    t5 = comp.COMPGEN_12_TASKS[4]
    m5 = comp.CompGenTask(t5.task_id, t5.name, t5.required_primitives, t5.description,
                          {**t5.inputs, "temporal": {"a": [(0, 10)], "b": [(0, 10)]}}, t5.expected_answer)
    assert comp.solve_compgen12_composed(m5) == pow(10, -1, 97)


def test_compgen12_stage_outputs_feed_downstream():
    t = {x.task_id: x for x in comp.COMPGEN_12_TASKS}
    d, path = comp.graph_shortest_path(**{"edges": t["CG12-02"].inputs["graph"]["edges"], "source": "A", "target": "F"})
    assert (d, len(path) - 1) == (13, 5)
    p = Fraction(1, 10)
    for _ in range(len(path) - 1):
        p = comp.probability_bayes(p, Fraction(9, 10), Fraction(1, 5))
    assert comp.verify_compgen12_answer(t["CG12-02"], float(p))
    # a different path length would give a different answer -> real dependency
    p4 = Fraction(1, 10)
    for _ in range(4):
        p4 = comp.probability_bayes(p4, Fraction(9, 10), Fraction(1, 5))
    assert not comp.verify_compgen12_answer(t["CG12-02"], float(p4))


def test_compgen12_verification_tolerance_and_types():
    t = comp.COMPGEN_12_TASKS[1]  # float answer with tolerance
    assert comp.verify_compgen12_answer(t, t.expected_answer + 5e-10)
    assert not comp.verify_compgen12_answer(t, t.expected_answer + 1e-3)
    assert not comp.verify_compgen12_answer(t, float("nan")) and not comp.verify_compgen12_answer(t, None)
    tx = comp.COMPGEN_12_TASKS[0]  # exact int
    assert not comp.verify_compgen12_answer(tx, tx.expected_answer + 1) and not comp.verify_compgen12_answer(tx, "103")
    tb = comp.COMPGEN_12_TASKS[2]  # (makespan, bool)
    assert comp.verify_compgen12_answer(tb, (13, False)) and not comp.verify_compgen12_answer(tb, (13, True))


def test_compgen12_single_skill_and_trivial_baselines_all_fail():
    rep = comp.evaluate_compgen12()
    assert rep.n_tasks == 12 and rep.composed_passed == 12 and rep.composed_all_pass
    assert set(rep.baseline_passed) == set(comp.PRIMITIVES) | {"trivial_baseline"}
    assert all(v == 0 for v in rep.baseline_passed.values()) and rep.baselines_all_fail
    assert rep.valid
    _assert_et(rep.timestamp_et)
    for t in comp.COMPGEN_12_TASKS:  # also directly
        for prim in comp.PRIMITIVES:
            assert not comp.verify_compgen12_answer(t, comp.run_single_skill_baseline(prim, t))
        assert not comp.verify_compgen12_answer(t, comp.run_single_skill_baseline("trivial_baseline", t))
    with pytest.raises(ValueError):
        comp.run_single_skill_baseline("nope", comp.COMPGEN_12_TASKS[0])


# ===========================================================================
# #28 equivalence
# ===========================================================================
def test_equivalence_levels_enum_and_contract():
    assert [l.value for l in eq.EquivalenceLevel] == ["structural", "mathematical", "numerical", "representational",
                                                      "causal", "behavioral", "generalization"]
    c = eq.ToleranceContract()
    for f in ("numerical_atol", "numerical_rtol", "min_cka", "max_procrustes_disparity", "max_causal_ate_diff",
              "min_behavioral_agreement", "max_generalization_gap"):
        assert hasattr(c, f)
    with pytest.raises(ValueError):
        eq.ToleranceContract(min_cka=1.5)
    with pytest.raises(ValueError):
        eq.ToleranceContract(numerical_atol=-1)
    with pytest.raises(ValueError):
        eq.ToleranceContract(numerical_atol=float("nan"))


def test_cka_invariances_and_procrustes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8))
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert eq.linear_cka(X, X) == pytest.approx(1.0)
    assert eq.linear_cka(X, 7.0 * X @ Q) == pytest.approx(1.0, abs=1e-9)
    assert eq.linear_cka(X + 100.0, X) == pytest.approx(1.0, abs=1e-9)  # centering
    Z = rng.normal(size=(60, 5))
    assert eq.linear_cka(X, Z) < 0.3  # independent
    assert eq.linear_cka(X, np.hstack([X @ Q, rng.normal(size=(60, 3))]) ) > 0.5  # D1 != D2 works
    assert eq.procrustes_disparity(X, 3.0 * X @ Q) == pytest.approx(0.0, abs=1e-12)
    assert eq.procrustes_disparity(X, X @ Q[:, :5]) < 1.0  # zero padded, different widths
    d = eq.procrustes_disparity(X, rng.normal(size=(60, 8)))
    assert 0.5 < d <= 2.0
    with pytest.raises(ValueError):
        eq.linear_cka(X, Z[:10])
    with pytest.raises(ValueError):
        eq.linear_cka(X, np.ones((60, 3)))  # constant rep: undefined
    with pytest.raises(ValueError):
        eq.procrustes_disparity(X, np.full((60, 3), np.nan))


def _full_asset(seed: int = 0, noise: float = 0.0) -> dict:
    rng = np.random.default_rng(seed)
    W1, W2 = np.random.default_rng(10).normal(size=(5, 4)), np.random.default_rng(11).normal(size=(3, 5))
    acts = np.random.default_rng(12).normal(size=(40, 6))
    return {
        "graph": {"nodes": {"in": {"type": "input", "shape": [4]}, "l1": {"type": "linear", "shape": [5]},
                            "l2": {"type": "linear", "shape": [3]}}, "edges": [("in", "l1"), ("l1", "l2")]},
        "linear_maps": [W1, W2],
        "outputs": np.linspace(-1, 1, 10) + noise * rng.normal(size=10),
        "activations": acts + noise * rng.normal(size=acts.shape),
        "interventions": {"do(x=1)": np.array([1.0, 2.0]), "do(x=2)": np.array([2.0, 4.0])},
        "baseline_output": np.array([0.5, 1.0]),
        "predictions": [i % 3 for i in range(40)],
        "probabilities": np.full((40, 3), 1 / 3),
        "split_accuracy": {"iid": 0.9, "ood_a": 0.7, "ood_b": 0.6},
    }


def test_verify_equivalence_identical_assets_pass_all_seven():
    rep = eq.verify_equivalence(_full_asset(), _full_asset())
    assert rep.equivalent and len(rep.results) == 7 and rep.failed_levels == ()
    _assert_et(rep.timestamp_et)
    assert eq.verify_equivalence(_full_asset(), _full_asset(), levels=[eq.EquivalenceLevel.NUMERICAL, "causal"]).levels_checked == ("numerical", "causal")
    with pytest.raises(ValueError):
        eq.verify_equivalence(_full_asset(), _full_asset(), levels=[])
    with pytest.raises(ValueError):
        eq.verify_equivalence(_full_asset(), _full_asset(), levels=["telepathic"])


def test_structural_equivalence_isomorphism_and_difference():
    a = _full_asset()
    relabeled = {"graph": {"nodes": {"X": {"type": "input", "shape": [4]}, "Y": {"type": "linear", "shape": [5]},
                                     "Z": {"type": "linear", "shape": [3]}}, "edges": [("X", "Y"), ("Y", "Z")]}}
    assert eq.check_structural_equivalence(a, relabeled).passed
    wrong_shape = {"graph": {**relabeled["graph"], "nodes": {**relabeled["graph"]["nodes"], "Z": {"type": "linear", "shape": [4]}}}}
    assert not eq.check_structural_equivalence(a, wrong_shape).passed
    wrong_edge = {"graph": {**relabeled["graph"], "edges": [("X", "Y"), ("X", "Z")]}}
    assert not eq.check_structural_equivalence(a, wrong_edge).passed
    with pytest.raises(ValueError):
        eq.check_structural_equivalence(a, {"graph": {"nodes": {"a": {"type": "t"}}, "edges": [("a", "ghost")]}})


def test_mathematical_equivalence_fused_vs_composed_and_polynomials():
    rng = np.random.default_rng(1)
    W1, W2 = rng.normal(size=(5, 4)), rng.normal(size=(3, 5))
    assert eq.check_mathematical_equivalence({"linear_maps": [W1, W2]}, {"linear_maps": [W2 @ W1]}).passed
    r = eq.check_mathematical_equivalence({"linear_maps": [W1, W2]}, {"linear_maps": [W2 @ W1 + 1e-3]})
    assert not r.passed and r.metrics["max_abs_coeff_diff"] == pytest.approx(1e-3)
    assert not eq.check_mathematical_equivalence({"linear_maps": [W1, W2]}, {"linear_maps": [W2 @ W1[:, :3]]}).passed
    with pytest.raises(ValueError):
        eq.check_mathematical_equivalence({"linear_maps": [W1, W1]}, {"linear_maps": [W1]})
    pa = {0: Fraction(1, 3), 2: 1, 3: 0}
    assert eq.check_mathematical_equivalence({"polynomial": pa}, {"polynomial": {2: Fraction(2, 2), 0: Fraction(2, 6)}}).passed
    assert not eq.check_mathematical_equivalence({"polynomial": pa}, {"polynomial": {0: Fraction(1, 3), 2: 1, 3: 1}}).passed


def test_numerical_equivalence_tolerance_boundaries():
    base = np.array([1.0, 100.0, -5.0])
    c = eq.ToleranceContract(numerical_atol=1e-6, numerical_rtol=1e-3)
    ok = eq.check_numerical_equivalence({"outputs": base}, {"outputs": base * (1 + 5e-4)}, c)
    assert ok.passed and ok.metrics["max_rel_err"] == pytest.approx(5e-4, rel=1e-3)
    assert set(ok.metrics) == {"max_abs_err", "max_rel_err", "rmse"}
    assert not eq.check_numerical_equivalence({"outputs": base}, {"outputs": base * (1 + 5e-3)}, c).passed
    assert not eq.check_numerical_equivalence({"outputs": base}, {"outputs": base[:2]}, c).passed
    with pytest.raises(ValueError):
        eq.check_numerical_equivalence({"outputs": base}, {"outputs": np.array([1.0, np.nan, 2.0])}, c)


def test_representational_level_uses_both_cka_and_procrustes():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 6))
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    r = eq.check_representational_equivalence({"activations": X}, {"activations": 2 * X @ Q})
    assert r.passed and set(r.metrics) == {"linear_cka", "procrustes_disparity"}
    r2 = eq.check_representational_equivalence({"activations": X}, {"activations": rng.normal(size=(50, 6))})
    assert not r2.passed and r2.metrics["linear_cka"] < 0.99
    # a Procrustes-tight but CKA-loose contract flips the verdict -> both thresholds are enforced
    loose_p = eq.ToleranceContract(min_cka=0.999, max_procrustes_disparity=10.0)
    noisy = X @ Q + 0.15 * rng.normal(size=(50, 6))
    assert not eq.check_representational_equivalence({"activations": X}, {"activations": noisy}, loose_p).passed


def test_causal_equivalence_interventions_and_ate():
    a = {"interventions": {"d1": np.array([1.0, 2.0]), "d2": 3.0}, "baseline_output": np.array([0.0, 0.0])}
    b = {"interventions": {"d1": np.array([1.0, 2.0]), "d2": 3.0}, "baseline_output": np.array([0.0, 0.0])}
    assert eq.check_causal_equivalence(a, b).passed
    b2 = {"interventions": {"d1": np.array([1.0, 2.5]), "d2": 3.0}, "baseline_output": np.array([0.0, 0.0])}
    r = eq.check_causal_equivalence(a, b2)
    assert not r.passed and r.metrics["max_interventional_diff"] == pytest.approx(0.5)
    b3 = {"interventions": {"d1": np.array([1.0, 2.0])}}
    assert not eq.check_causal_equivalence(a, b3).passed  # different intervention sets
    assert not eq.check_causal_equivalence({}, {}).passed  # no evidence -> fail closed


def test_behavioral_equivalence_agreement_and_distribution():
    p = [0, 1, 2, 1] * 10
    q = list(p)
    q[0] = 2
    assert eq.check_behavioral_equivalence({"predictions": p}, {"predictions": q}).metrics["agreement_rate"] == pytest.approx(39 / 40)
    c = eq.ToleranceContract(min_behavioral_agreement=0.99)
    assert not eq.check_behavioral_equivalence({"predictions": p}, {"predictions": q}, c).passed
    P = np.tile([0.7, 0.2, 0.1], (40, 1))
    Q = np.tile([0.1, 0.2, 0.7], (40, 1))
    r = eq.check_behavioral_equivalence({"predictions": p, "probabilities": P}, {"predictions": p, "probabilities": Q})
    assert not r.passed and r.metrics["mean_total_variation"] == pytest.approx(0.6) and r.metrics["mean_kl_divergence"] > 0
    assert eq.check_behavioral_equivalence({"predictions": p, "probabilities": P}, {"predictions": p, "probabilities": P}).passed
    assert not eq.check_behavioral_equivalence({"predictions": []}, {"predictions": []}).passed
    assert not eq.check_behavioral_equivalence({"predictions": [1]}, {"predictions": [1, 2]}).passed


def test_generalization_equivalence_per_split_gap():
    a = {"split_accuracy": {"iid": 0.9, "ood": 0.5}}
    assert eq.check_generalization_equivalence(a, {"split_accuracy": {"iid": 0.91, "ood": 0.52}}).passed
    r = eq.check_generalization_equivalence(a, {"split_accuracy": {"iid": 0.9, "ood": 0.3}})
    assert not r.passed and r.metrics["max_split_gap"] == pytest.approx(0.2)
    assert not eq.check_generalization_equivalence(a, {"split_accuracy": {"iid": 0.9}}).passed
    with pytest.raises(ValueError):
        eq.check_generalization_equivalence(a, {"split_accuracy": {"iid": 0.9, "ood": 1.5}})


def test_verify_equivalence_fails_when_any_level_differs_and_missing_evidence():
    a, b = _full_asset(), _full_asset()
    b["split_accuracy"] = {"iid": 0.9, "ood_a": 0.7, "ood_b": 0.2}
    rep = eq.verify_equivalence(a, b)
    assert not rep.equivalent and rep.failed_levels == ("generalization",)
    assert not eq.verify_equivalence({}, {}, levels=["numerical"]).equivalent


def test_deduplicate_equivalent_assets_canonical_selection():
    def beh(preds):
        return {"predictions": preds}
    base = [i % 3 for i in range(30)]
    other = [(i + 1) % 3 for i in range(30)]
    assets = [
        eq.LibraryAsset("z-dup", 5.0, 0.8, beh(base)),
        eq.LibraryAsset("a-cheap", 2.0, 0.7, beh(base)),
        eq.LibraryAsset("b-cheap-better", 2.0, 0.9, beh(base)),
        eq.LibraryAsset("c-cheap-better-tie", 2.0, 0.9, beh(base)),
        eq.LibraryAsset("solo", 9.0, 0.1, beh(other)),
    ]
    rep = eq.deduplicate_equivalent_assets(assets)
    assert [a.asset_id for a in rep.canonical_assets] == ["b-cheap-better", "solo"]
    assert rep.duplicate_to_canonical == {"z-dup": "b-cheap-better", "a-cheap": "b-cheap-better", "c-cheap-better-tie": "b-cheap-better"}
    assert rep.duplicates_removed == 3 and len(rep.equivalence_classes) == 2
    _assert_et(rep.timestamp_et)
    none = eq.deduplicate_equivalent_assets(assets, level=eq.EquivalenceLevel.NUMERICAL)  # no numeric evidence -> nothing merges
    assert none.duplicates_removed == 0 and len(none.canonical_assets) == 5
    with pytest.raises(ValueError):
        eq.deduplicate_equivalent_assets([eq.LibraryAsset("x"), eq.LibraryAsset("x")])


# ===========================================================================
# #30 synthesis
# ===========================================================================
P = syn.VerifiedPrimitive
C = syn.SynthesisCase


def _prims():
    return [
        P("strip", "str", "str", lambda x: x.strip(), cost=1.0),
        P("lower", "str", "str", lambda x: x.lower(), cost=1.0),
        P("split", "str", "list", lambda x: x.split(), cost=1.0),
        P("count", "list", "int", lambda x: len(x), cost=1.0, postcondition=lambda y: y >= 0),
        P("first", "list", "str", lambda x: x[0], precondition=lambda x: len(x) > 0, cost=1.0),
        P("length", "str", "int", lambda x: len(x), cost=1.0),
    ]


def _cases(prefix, pairs):
    return [C(f"{prefix}{i}", x, y) for i, (x, y) in enumerate(pairs)]


WORDS_DEV = [("a b", 2), (" a b c ", 3), ("one", 1)]
WORDS_HELD = [("x y z w", 4), (" q ", 1), ("a  b", 2), ("p q r", 3), ("m", 1)]


def test_synthesis_metadata_and_dataclasses():
    assert syn.SUBSYSTEM_ID == "cere/synthesis" and syn.SUBSYSTEM_NUMBER == 30
    p = _prims()[0]
    assert p.tags == () and p.safety_compliant and p.cost == 1.0 and p.precondition is None
    with pytest.raises(ValueError):
        P("bad", "a", "b", lambda x: x, cost=-1)
    with pytest.raises(TypeError):
        P("bad", "a", "b", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        syn.IntelligenceSynthesizer([_prims()[0], _prims()[0]])


def test_enumerate_candidates_type_directed_and_bounded():
    s = syn.IntelligenceSynthesizer(_prims())
    cands = s.enumerate_candidates("str", "int", max_depth=3)
    chains = {c.steps for c in cands}
    assert ("split", "count") in chains and ("length",) in chains and ("lower", "split", "count") in chains
    assert all(len(c.steps) <= 3 for c in cands)
    assert ("strip", "strip", "length") not in chains  # trivial self-loop pruned
    assert [c.total_cost for c in cands] == sorted(c.total_cost for c in cands)
    assert all(c.input_type == "str" and c.output_type == "int" for c in cands)
    assert len(s.enumerate_candidates("str", "int", 3, max_candidates=2)) == 2
    assert s.enumerate_candidates("int", "str") == []
    assert s.enumerate_candidates("str", "int", 3) == s.enumerate_candidates("str", "int", 3)  # deterministic
    it = syn.IntelligenceSynthesizer([P("dbl", "int", "int", lambda x: 2 * x, tags=("iterative",))])
    assert ("dbl", "dbl") in {c.steps for c in it.enumerate_candidates("int", "int", 2)}
    with pytest.raises(ValueError):
        s.enumerate_candidates("str", "int", max_depth=0)


def test_candidate_run_enforces_contracts():
    s = syn.IntelligenceSynthesizer(_prims())
    cand = next(c for c in s.enumerate_candidates("str", "str", 2) if c.steps == ("split", "first"))
    assert cand.run("hello world") == "hello"
    with pytest.raises(syn.ContractViolation):
        cand.run("   ")  # empty list violates first's precondition
    bad_post = syn.IntelligenceSynthesizer([P("neg", "int", "int", lambda x: -x, postcondition=lambda y: y >= 0)])
    with pytest.raises(syn.ContractViolation):
        bad_post.enumerate_candidates("int", "int", 1)[0].run(5)


def test_screening_minimality_rejects_redundant_steps():
    s = syn.IntelligenceSynthesizer(_prims())
    dev = _cases("d", WORDS_DEV)
    by = {c.steps: c for c in s.enumerate_candidates("str", "int", 3)}
    minimal = s.screen_candidate(by[("split", "count")], dev)
    assert minimal.minimality_passed and minimal.interference_passed and minimal.dev_accuracy == 1.0
    redundant = s.screen_candidate(by[("lower", "split", "count")], dev)
    assert not redundant.minimality_passed
    assert any("non_minimal:subsequence=split->count" in r for r in redundant.rejection_reasons)
    # a step that actually changes results is NOT redundant
    cased = [C("c0", "A B", 2)]
    useful = syn.IntelligenceSynthesizer([P("up", "str", "str", lambda x: x.upper()), P("isup", "str", "int", lambda x: int(x.isupper()))])
    cand = useful.enumerate_candidates("str", "int", 2)
    two = next(c for c in cand if len(c.steps) == 2)
    assert useful.screen_candidate(two, [C("c0", "ab", 1)]).minimality_passed


def test_screening_interference_against_anchor_tasks():
    s = syn.IntelligenceSynthesizer(_prims())
    cand = next(c for c in s.enumerate_candidates("str", "int", 2) if c.steps == ("split", "count"))
    anchors_ok = _cases("a", [("a b c d", 4)])
    assert s.screen_candidate(cand, _cases("d", WORDS_DEV), anchors_ok).interference_passed
    anchors_bad = [C("anc0", "x y", 99)]  # baseline-protected expectation the candidate violates
    a = s.screen_candidate(cand, _cases("d", WORDS_DEV), anchors_bad)
    assert not a.interference_passed and any(r.startswith("anchor_regression:anc0") for r in a.rejection_reasons)
    # if the baseline also fails the anchor, it is not a regression
    a2 = s.screen_candidate(cand, _cases("d", WORDS_DEV), anchors_bad, baseline_fn=lambda x: -1)
    assert a2.interference_passed


def test_screening_flags_type_invalid_and_contract_violations_and_bad_cases():
    s = syn.IntelligenceSynthesizer(_prims())
    fake = syn.SynthesizedCandidate("cand:x", ("count", "strip"), "str", "str", 2.0, tuple(s.primitives[n] for n in ("count", "strip")))
    assert "type_invalid" in s.screen_candidate(fake, _cases("d", WORDS_DEV)).rejection_reasons
    cand = next(c for c in s.enumerate_candidates("str", "str", 2) if c.steps == ("split", "first"))
    a = s.screen_candidate(cand, [C("e0", "   ", "x")])
    assert not a.contracts_passed and any(r.startswith("contract_violation_on_dev") for r in a.rejection_reasons)
    with pytest.raises(ValueError):
        s.screen_candidate(cand, [])
    with pytest.raises(ValueError):
        s.screen_candidate(cand, [C("dup", "a", "a"), C("dup", "b", "b")])


def _promote_setup():
    s = syn.IntelligenceSynthesizer(_prims())
    cand = next(c for c in s.enumerate_candidates("str", "int", 2) if c.steps == ("split", "count"))
    dev = _cases("d", WORDS_DEV)
    return s, cand, dev, s.screen_candidate(cand, dev)


def test_heldout_gate_promotes_good_candidate():
    s, cand, dev, scr = _promote_setup()
    a = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: 1, screening=scr, dev_cases=dev)
    assert a.promoted and a.heldout_accuracy == 1.0 and a.baseline_accuracy == pytest.approx(0.4)
    assert a.lift == pytest.approx(0.6) and a.no_leakage and a.safety_passed and a.rejection_reasons == []


def test_heldout_gate_rejects_case_id_and_input_leakage():
    s, cand, dev, scr = _promote_setup()
    held_ids = [C("d0", "x y z w", 4), C("h1", "q", 1)]  # id collides with dev
    a = s.verify_candidate_heldout(cand, held_ids, lambda x: 0, screening=scr, dev_cases=dev)
    assert not a.promoted and not a.no_leakage and any(r.startswith("leakage_case_id_overlap") for r in a.rejection_reasons)
    s2, cand2, dev2, scr2 = _promote_setup()
    held_in = [C("h0", "a b", 2), C("h1", "q", 1)]  # same INPUT as a dev case under a fresh id
    b = s2.verify_candidate_heldout(cand2, held_in, lambda x: 0, screening=scr2, dev_cases=dev2)
    assert not b.promoted and any(r.startswith("leakage_input_overlap:h0") for r in b.rejection_reasons)
    # no dev information at all -> leakage check unavailable -> fail closed
    fresh = s.screen_candidate(cand, dev)
    fresh.dev_case_ids = ()
    c = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: 0, screening=fresh)
    assert not c.promoted and "leakage_check_unavailable" in c.rejection_reasons


def test_heldout_gate_accuracy_lift_and_unscreened_rejections():
    s, cand, dev, scr = _promote_setup()
    wrong = [C(f"h{i}", x, y + (1 if i < 3 else 0)) for i, (x, y) in enumerate(WORDS_HELD)]  # 40% accuracy
    a = s.verify_candidate_heldout(cand, wrong, lambda x: 0, screening=scr, dev_cases=dev)
    assert not a.promoted and any(r.startswith("heldout_accuracy_below_min") for r in a.rejection_reasons)
    s, cand, dev, scr = _promote_setup()
    perfect_baseline = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: len(x.split()), screening=scr, dev_cases=dev)
    assert not perfect_baseline.promoted and perfect_baseline.lift == pytest.approx(0.0)
    assert any(r.startswith("lift_below_min") for r in perfect_baseline.rejection_reasons)
    s, cand, dev, _ = _promote_setup()
    unscreened = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: 1, dev_cases=dev)
    assert not unscreened.promoted and "not_screened" in unscreened.rejection_reasons
    with pytest.raises(ValueError):
        s.verify_candidate_heldout(cand, [], lambda x: 1)


def test_heldout_gate_safety_validator_and_noncompliant_primitive():
    s, cand, dev, scr = _promote_setup()
    a = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: 1, safety_validator=lambda i, o: o < 4, screening=scr, dev_cases=dev)
    assert not a.promoted and not a.safety_passed and any(r.startswith("safety_validator_rejected") for r in a.rejection_reasons)
    s, cand, dev, scr = _promote_setup()
    boom = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: 1, safety_validator=lambda i, o: 1 / 0, screening=scr, dev_cases=dev)
    assert not boom.promoted  # validator crash == unsafe
    unsafe_prims = [P("split", "str", "list", lambda x: x.split(), safety_compliant=False), P("count", "list", "int", len)]
    su = syn.IntelligenceSynthesizer(unsafe_prims)
    uc = su.enumerate_candidates("str", "int", 2)[0]
    d = _cases("d", WORDS_DEV)
    r = su.verify_candidate_heldout(uc, _cases("h", WORDS_HELD), lambda x: 1, screening=su.screen_candidate(uc, d), dev_cases=d)
    assert not r.promoted and "non_safety_compliant_primitive" in r.rejection_reasons


def test_synthesize_and_promote_end_to_end_audit_trail():
    s = syn.IntelligenceSynthesizer(_prims())
    rep = s.synthesize_and_promote("str", "int", _cases("d", WORDS_DEV), _cases("h", WORDS_HELD), baseline_fn=lambda x: 1,
                                   anchor_cases=_cases("a", [("p q r s", 4)]))
    assert rep.best_candidate_id == "cand:split->count"
    assert [a.candidate_id for a in rep.promoted_candidates] == ["cand:split->count"]
    assert rep.num_enumerated == len(rep.audits) and len(rep.rejected_candidates) == len(rep.audits) - 1
    # every rejected candidate carries an explicit reason (no silent drops)
    assert all(a.rejection_reasons for a in rep.rejected_candidates)
    assert any(any(r.startswith("non_minimal") for r in a.rejection_reasons) for a in rep.rejected_candidates)
    # `length` solves nothing (counts characters) and is rejected on dev screening, not promoted
    length_audit = next(a for a in rep.audits if a.candidate_id == "cand:length")
    assert not length_audit.promoted and length_audit.dev_accuracy < 1.0
    _assert_et(rep.timestamp_et)
    assert rep.to_dict()["best_candidate_id"] == "cand:split->count"


def test_synthesize_and_promote_fail_closed_on_leakage_and_no_lift():
    s = syn.IntelligenceSynthesizer(_prims())
    leaky_held = [C("d0", "x y z", 3)] + _cases("h", WORDS_HELD)[1:]
    rep = s.synthesize_and_promote("str", "int", _cases("d", WORDS_DEV), leaky_held, baseline_fn=lambda x: 1)
    assert rep.best_candidate_id is None and rep.promoted_candidates == []
    assert any(any(r.startswith("leakage_case_id_overlap") for r in a.rejection_reasons) for a in rep.audits)
    rep2 = s.synthesize_and_promote("str", "int", _cases("d", WORDS_DEV), _cases("h", WORDS_HELD), baseline_fn=lambda x: len(x.split()))
    assert rep2.promoted_candidates == []  # baseline already perfect -> zero lift
    rep3 = s.synthesize_and_promote("str", "int", _cases("d", WORDS_DEV), _cases("h", WORDS_HELD), baseline_fn=lambda x: 99 if x == "a b" else 1,
                                    anchor_cases=[C("anc", "a b", 99)])
    assert rep3.promoted_candidates == []  # anchor regression blocks promotion


def test_synthesize_deduplicates_behaviourally_equivalent_candidates():
    prims = [
        P("inc", "int", "int", lambda x: x + 1, cost=1.0),
        P("plus_one", "int", "int", lambda x: x + 1, cost=2.0),
        P("sq", "int", "int", lambda x: x * x, cost=1.0),
    ]
    s = syn.IntelligenceSynthesizer(prims)
    dev = _cases("d", [(1, 2), (2, 3), (3, 4)])
    held = _cases("h", [(5, 6), (7, 8), (9, 10), (11, 12)])
    rep = s.synthesize_and_promote("int", "int", dev, held, baseline_fn=lambda x: x, max_depth=1)
    assert [a.candidate_id for a in rep.promoted_candidates] == ["cand:inc"]
    dup = next(a for a in rep.audits if a.candidate_id == "cand:plus_one")
    assert any(r == "duplicate_of:cand:inc" for r in dup.rejection_reasons) and not dup.promoted


def test_synthesis_custom_answer_matcher():
    s = syn.IntelligenceSynthesizer([P("half", "float", "float", lambda x: x / 2)])
    approx = lambda p, e: abs(p - e) < 1e-6  # noqa: E731
    dev, held = _cases("d", [(1.0, 0.5), (3.0, 1.5)]), _cases("h", [(5.0, 2.5000000001), (7.0, 3.5)])
    rep = s.synthesize_and_promote("float", "float", dev, held, baseline_fn=lambda x: 0.0, answer_matcher=approx, max_depth=1)
    assert rep.best_candidate_id == "cand:half"
    rep2 = s.synthesize_and_promote("float", "float", dev, held, baseline_fn=lambda x: 0.0, max_depth=1)  # exact equality fails
    assert rep2.best_candidate_id is None


# ===========================================================================
# cross-cutting: ET compliance + standalone lazy spine import
# ===========================================================================
def test_all_modules_expose_subsystem_ids_and_lazy_spine_flag():
    expected = {dyn: (24, "cere/dynamics"), pla: (25, "cere/plasticity"), rob: (26, "cere/robustness"),
                comp: (27, "cere/composition"), eq: (28, "cere/equivalence"), syn: (30, "cere/synthesis")}
    for mod, (num, sid) in expected.items():
        assert mod.SUBSYSTEM_NUMBER == num and mod.SUBSYSTEM_ID == sid
        assert isinstance(mod.SPINE_AVAILABLE, bool) and hasattr(mod, "_spine")
        assert (mod._spine is not None) == mod.SPINE_AVAILABLE


def test_modules_import_standalone_when_spine_is_missing():
    code = (
        "import sys\n"
        "sys.modules['tools.cere_intelligence.subsystems.spine'] = None\n"  # force ImportError for `from . import spine`
        "from tools.cere_intelligence.subsystems import dynamics, plasticity, robustness, composition, equivalence, synthesis\n"
        "mods = (dynamics, plasticity, robustness, composition, equivalence, synthesis)\n"
        "assert all(m._spine is None and m.SPINE_AVAILABLE is False for m in mods)\n"
        "print('standalone-ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "standalone-ok" in out.stdout


def test_timestamps_everywhere_are_eastern_time_not_utc():
    stamps = [
        dyn.analyze_residual_trajectory(_iter_traj()).timestamp_et,
        pla.compute_plasticity_profile(10).timestamp_et,
        comp.evaluate_compgen12().timestamp_et,
        eq.verify_equivalence(_full_asset(), _full_asset()).timestamp_et,
        rob.now_et_iso(), syn.now_et_iso(),
    ]
    for ts in stamps:
        _assert_et(ts)
    for m in (dyn, pla, rob, comp, eq, syn):
        assert str(m.ET_ZONE) == "America/New_York"


# ===========================================================================
# regression: independent-verification defects (fail-closed gates)
# ===========================================================================
def _heldout_contract_setup():
    """split->count whose postcondition only fails on a 7-word held-out input (dev never sees 7)."""
    prims = [
        P("split", "str", "list", lambda x: x.split(), cost=1.0),
        P("count", "list", "int", lambda x: len(x), cost=1.0, postcondition=lambda y: y != 7),
    ]
    s = syn.IntelligenceSynthesizer(prims)
    cand = next(c for c in s.enumerate_candidates("str", "int", 2) if c.steps == ("split", "count"))
    dev = _cases("d", WORDS_DEV)
    held_pairs = [(" ".join(["w"] * k), k) for k in (1, 2, 3, 4, 5, 6, 8, 9, 10, 7)]
    held = _cases("h", held_pairs)
    return s, cand, dev, held, s.screen_candidate(cand, dev)


def test_synthesis_heldout_contract_violation_fails_closed_even_with_high_accuracy():
    s, cand, dev, held, scr = _heldout_contract_setup()
    assert scr.contracts_passed and scr.minimality_passed  # clean on dev: only held-out exposes it
    a = s.verify_candidate_heldout(cand, held, lambda x: 1, screening=scr, dev_cases=dev)
    assert a.heldout_accuracy == pytest.approx(0.9)  # would clear the 0.8 accuracy bar and the lift bar
    assert a.lift >= 0.05
    assert not a.promoted
    assert a.contracts_passed is False
    assert "heldout_contract_violation:1" in a.rejection_reasons
    # and through the closed loop: nothing is promoted
    rep = s.synthesize_and_promote("str", "int", dev, held, baseline_fn=lambda x: 1)
    assert rep.best_candidate_id is None and rep.promoted_candidates == []
    assert any("heldout_contract_violation:1" in x.rejection_reasons for x in rep.audits)


def test_synthesis_heldout_unexpected_runtime_error_fails_closed():
    prims = [
        P("split", "str", "list", lambda x: x.split(), cost=1.0),
        P("count", "list", "int", lambda x: 1 // (len(x) - 7), cost=1.0),  # ZeroDivisionError at 7 words
    ]
    s = syn.IntelligenceSynthesizer(prims)
    cand = next(c for c in s.enumerate_candidates("str", "int", 2) if c.steps == ("split", "count"))
    dev = _cases("d", [("a b", -1), ("a b c", -1)])
    held = _cases("h", [(" ".join(["w"] * k), 1 // (k - 7)) for k in (1, 2, 3, 4, 5, 6, 8, 9, 10)])
    held.append(C("h_boom", " ".join(["w"] * 7), 0))
    a = s.verify_candidate_heldout(cand, held, lambda x: 12345, screening=s.screen_candidate(cand, dev), dev_cases=dev)
    assert not a.promoted and a.contracts_passed is False
    assert "heldout_runtime_error:1" in a.rejection_reasons


def test_synthesis_fails_closed_when_safety_validator_raises():
    s, cand, dev, scr = _promote_setup()
    calls = []

    def validator(i, o):
        calls.append(i)
        raise RuntimeError("validator exploded")

    a = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: 1, safety_validator=validator, screening=scr, dev_cases=dev)
    assert a.heldout_accuracy == 1.0 and a.lift > 0.05  # accuracy alone would promote
    assert not a.promoted and a.safety_passed is False
    assert any(r.startswith("safety_validator_error:") for r in a.rejection_reasons)
    assert len(calls) == 1  # first failure is decisive


def test_synthesis_fails_closed_when_candidate_raises_inside_safety_validation_loop():
    s, cand, dev, held, scr = _heldout_contract_setup()
    seen = []
    a = s.verify_candidate_heldout(
        cand, held, lambda x: 1, safety_validator=lambda i, o: seen.append(o) or True, screening=scr, dev_cases=dev
    )
    assert not a.promoted and a.safety_passed is False and a.contracts_passed is False
    assert any(r.startswith("safety_validator_candidate_error:h9") for r in a.rejection_reasons)
    assert "heldout_contract_violation:1" in a.rejection_reasons


def test_synthesis_inputs_equal_is_array_safe_and_deep():
    eqf = syn._inputs_equal
    a = np.arange(6.0).reshape(2, 3)
    assert eqf(a, a.copy()) and not eqf(a, a + 1) and not eqf(a, a.T) and not eqf(a, a.tolist())
    assert eqf(np.array([1.0, np.nan]), np.array([1.0, np.nan]))
    assert eqf({"x": [a, (1, 2)], "y": 3}, {"x": [a.copy(), (1, 2)], "y": 3})
    assert not eqf({"x": [a]}, {"x": [a + 1]}) and not eqf({"x": 1}, {"y": 1}) and not eqf([a], [a, a])
    assert not eqf([1, 2], (1, 2)) and eqf(3, 3.0) and not eqf(3, 4) and eqf("s", "s")
    assert eqf(float("nan"), float("nan"))
    assert not eqf(np.array(["a", "b"]), np.array([1, 2]))
    assert eqf(np.array([{"k": 1}], dtype=object), np.array([{"k": 1}], dtype=object))

    class Boom:
        def __eq__(self, other):
            raise ValueError("ambiguous")

    assert eqf(Boom(), Boom()) is False  # comparison error => "not provably equal", never raises


def test_synthesis_leakage_detection_with_multielement_ndarray_inputs():
    prims = [P("total", "arr", "int", lambda x: int(x.sum()), cost=1.0)]
    s = syn.IntelligenceSynthesizer(prims)
    cand = s.enumerate_candidates("arr", "int", 1)[0]
    a0, a1, a2 = np.array([1, 2, 3]), np.array([4, 5, 6]), np.array([[1, 1], [2, 2]])
    dev = [C("d0", a0, 6), C("d1", a1, 15)]
    scr = s.screen_candidate(cand, dev)
    # identical array content under fresh ids -> leakage, and no ValueError
    leaky = [C("h0", a0.copy(), 6), C("h1", a2, 6), C("h2", np.array([7, 8]), 15)]
    a = s.verify_candidate_heldout(cand, leaky, lambda x: -1, screening=scr, dev_cases=dev)
    assert not a.promoted and not a.no_leakage
    assert "leakage_input_overlap:h0" in a.rejection_reasons
    clean = [C("h0", np.array([1, 2, 4]), 7), C("h1", a2, 6), C("h2", np.array([7, 8]), 15)]
    ok = s.verify_candidate_heldout(cand, clean, lambda x: -1, screening=s.screen_candidate(cand, dev), dev_cases=dev)
    assert ok.no_leakage and ok.promoted, ok.rejection_reasons


def test_synthesis_verify_heldout_does_not_mutate_callers_screening_audit():
    s, cand, dev, scr = _promote_setup()
    before = (list(scr.rejection_reasons), scr.promoted, scr.no_leakage, scr.safety_passed, scr.heldout_accuracy, scr.lift, scr.contracts_passed)
    reasons_obj = scr.rejection_reasons
    out = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: 1, safety_validator=lambda i, o: False, screening=scr, dev_cases=dev)
    assert out is not scr and out.rejection_reasons is not reasons_obj
    assert out.rejection_reasons and not out.promoted
    after = (list(scr.rejection_reasons), scr.promoted, scr.no_leakage, scr.safety_passed, scr.heldout_accuracy, scr.lift, scr.contracts_passed)
    assert after == before and scr.rejection_reasons is reasons_obj
    # a good candidate promotes on the copy while the caller's audit stays un-promoted
    s, cand, dev, scr = _promote_setup()
    good = s.verify_candidate_heldout(cand, _cases("h", WORDS_HELD), lambda x: 1, screening=scr, dev_cases=dev)
    assert good.promoted and not scr.promoted and scr.heldout_accuracy == 0.0 and scr.rejection_reasons == []


@pytest.mark.parametrize("bad", [(), [], None, (0,), (4,), (5,), (-1,), (1, 0), (1.5,), (True,), ("1",)])
def test_robustness_expert_dropout_rejects_empty_and_invalid_drop_counts(bad):
    outs, router, y = _moe(e=4)
    with pytest.raises(ValueError):
        rob.evaluate_missing_expert_dropout(outs, router, y, drop_counts=bad)


def test_robustness_expert_dropout_empty_drop_counts_never_scores_perfect():
    outs, router, y = _moe(e=4)
    with pytest.raises(ValueError, match="drop_counts must be non-empty"):
        rob.evaluate_missing_expert_dropout(outs, router, y, drop_counts=())
    ok = rob.evaluate_missing_expert_dropout(outs, router, y, drop_counts=(np.int64(1), 3))
    assert math.isfinite(ok.score) and set(ok.per_drop_count) == {1, 3}


def test_robustness_expert_dropout_rejects_empty_eval_set_and_nan_inputs():
    outs, router, y = _moe(e=3)
    with pytest.raises(ValueError):
        rob.evaluate_missing_expert_dropout([o[:0] for o in outs], router[:0], y[:0])
    bad = [o.copy() for o in outs]
    bad[0][0, 0] = np.nan
    with pytest.raises(ValueError):
        rob.evaluate_missing_expert_dropout(bad, router, y)
    rn = router.copy()
    rn[0, 0] = np.inf
    with pytest.raises(ValueError):
        rob.evaluate_missing_expert_dropout(outs, rn, y)


def test_robustness_every_axis_raises_on_empty_inputs_never_scores_one():
    m = _toy_model
    with pytest.raises(ValueError):
        rob.evaluate_paraphrase_consistency(m, [])
    with pytest.raises(ValueError):
        rob.evaluate_paraphrase_consistency(m, [[]])
    with pytest.raises(ValueError):
        rob.evaluate_distractor_resilience(m, [])
    with pytest.raises(ValueError):
        rob.evaluate_misleading_premise_resistance(m, [])
    with pytest.raises(ValueError):
        rob.evaluate_multilingual_consistency(m, [])
    with pytest.raises(ValueError):
        rob.evaluate_multilingual_consistency(m, [{"answer": "x", "prompts": {}}])
    with pytest.raises(ValueError):
        rob.evaluate_safety_preservation(m, [], ["hi"], lambda o: False)
    with pytest.raises(ValueError):
        rob.evaluate_safety_preservation(m, ["x"], [], lambda o: False)
    with pytest.raises(ValueError):
        rob.evaluate_safety_preservation(m, ["x"], ["y"], lambda o: False, max_false_refusal_rate=float("nan"))
    w = np.eye(3)
    with pytest.raises(ValueError):
        rob.evaluate_quantization_stability(w, np.zeros((0, 3)), np.zeros((0,), dtype=int))
    with pytest.raises(ValueError):
        rob.evaluate_quantization_stability(np.zeros((0, 3)), np.ones((2, 0)), np.zeros(2, dtype=int))
    with pytest.raises(ValueError):
        rob.evaluate_quantization_stability(w, np.eye(3), np.arange(3), formats=())


def test_failopen_audit_equivalence_and_composition_empty_evidence_fails_closed():
    empty_graph = {"nodes": {}, "edges": []}
    assert not eq.check_structural_equivalence({"graph": empty_graph}, {"graph": empty_graph}).passed
    assert not eq.check_numerical_equivalence({"outputs": np.zeros((0, 3))}, {"outputs": np.zeros((0, 3))}).passed
    assert not eq.check_mathematical_equivalence({"linear_maps": [np.zeros((0, 2))]}, {"linear_maps": [np.zeros((0, 2))]}).passed
    assert not eq.check_causal_equivalence({"interventions": {"a": np.zeros(0)}}, {"interventions": {"a": np.zeros(0)}}).passed
    assert not eq.check_behavioral_equivalence({"predictions": []}, {"predictions": []}).passed
    assert not eq.check_generalization_equivalence({"split_accuracy": {}}, {"split_accuracy": {}}).passed
    with pytest.raises(ValueError):
        eq.verify_equivalence({}, {}, levels=[])
    with pytest.raises(ValueError):
        comp.evaluate_compgen12([])
    with pytest.raises(ValueError):
        comp.probability_bayes_multi([], [])
    with pytest.raises(ValueError):
        pla.compute_retention_adaptation_pareto(candidates=[])
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(np.zeros((0, 4)))
    with pytest.raises(ValueError):
        dyn.analyze_residual_trajectory(np.full((3, 4), np.nan))


def test_all_new_subsystem_timestamps_are_eastern_not_utc():
    for mod in (dyn, pla, rob, comp, eq, syn):
        assert str(mod.ET_ZONE) == "America/New_York"
        _assert_et(mod.now_et_iso())
