"""Tests for cere/worldmodel, cere/spatiotemporal and cere/social subsystems.

Deterministic, fast, no skips.  Run with:
    uv run --with pytest --with numpy pytest -q \
        tools/cere_intelligence/tests/test_cere_subsystems_worldmodel_spatiotemporal_social.py
"""
from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tools.cere_intelligence.subsystems import social as soc  # noqa: E402
from tools.cere_intelligence.subsystems import spatiotemporal as st  # noqa: E402
from tools.cere_intelligence.subsystems import worldmodel as wm  # noqa: E402

_ET_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (EST|EDT)$")


# =========================================================================== #
# cere/worldmodel
# =========================================================================== #
def _counter_rule(state, action, rng):
    v = state.variables
    return {"x": v["x"] + action.params.get("dx", 1), "log": v["log"] + [action.name]}


def _counter_sim(invariants=None, graph=None):
    return wm.WorldModelSimulator(
        name="counter",
        transition_rule=wm.TransitionRule("counter_rule", _counter_rule),
        invariants=invariants or [],
        dependency_graph=graph or {},
    )


def _counter_state():
    return wm.WorldState(step=0, variables={"x": 10, "log": [], "bias": 0})


def _noisy_rule(state, action, rng):
    v = state.variables
    return {"x": v["x"] + v["bias"] + rng.gauss(0.0, 1.0)}


def _noisy_sim():
    return wm.WorldModelSimulator(
        name="noisy",
        transition_rule=wm.TransitionRule("noisy_rule", _noisy_rule, stochastic=True),
    )


def test_worldstate_clone_is_deep_and_hash_deterministic():
    s = wm.WorldState(step=3, variables={"a": [1, 2], "b": {"c": 5}}, metadata={"m": [0]})
    c = s.clone()
    assert c is not s and c == s
    c.variables["a"].append(99)
    c.variables["b"]["c"] = -1
    c.metadata["m"].append(1)
    assert s.variables == {"a": [1, 2], "b": {"c": 5}}
    assert s.metadata == {"m": [0]}
    h = s.state_hash()
    assert re.fullmatch(r"[0-9a-f]{64}", h)
    # Key order and timestamp do not matter; step and values do.
    twin = wm.WorldState(step=3, variables={"b": {"c": 5}, "a": [1, 2]}, timestamp_et="x")
    assert twin.state_hash() == h
    assert wm.WorldState(step=4, variables=s.variables).state_hash() != h
    assert c.state_hash() != h


def test_deterministic_multistep_rollout_does_not_mutate_initial_state():
    init = _counter_state()
    before_hash = init.state_hash()
    actions = [wm.WorldAction("add", {"dx": d}) for d in (1, 2, 3, 4)]
    res = _counter_sim().rollout(init, actions)
    assert init.state_hash() == before_hash and init.variables["log"] == []
    assert res.final_state.variables["x"] == 20
    assert res.final_state.variables["log"] == ["add"] * 4
    assert res.final_state.step == 4
    assert [s.state_after.variables["x"] for s in res.steps] == [11, 13, 16, 20]
    # S_{t+1} chains: each step's "before" is the previous step's "after"
    for prev, nxt in zip(res.steps, res.steps[1:]):
        assert prev.state_after.state_hash() == nxt.state_before.state_hash()
    assert res.initial_state.variables["x"] == 10 and res.all_invariants_held
    # Repeating gives an identical trajectory
    again = _counter_sim().rollout(init, actions)
    assert again.final_state.state_hash() == res.final_state.state_hash()


def test_seeded_stochastic_rollout_reproducible_and_seed_sensitive():
    sim = _noisy_sim()
    init = wm.WorldState(0, {"x": 0.0, "bias": 0.0})
    acts = [wm.WorldAction("tick") for _ in range(6)]
    a = sim.rollout(init, acts, seed=7).final_state.variables["x"]
    b = sim.rollout(init, acts, seed=7).final_state.variables["x"]
    c = sim.rollout(init, acts, seed=8).final_state.variables["x"]
    assert a == b
    assert a != c
    assert a != 0.0


def test_soft_invariant_violation_recorded_without_raising():
    soft = wm.InvariantCheck("x_small", lambda s: s.variables["x"] < 13, "x below 13", hard=False)
    sim = _counter_sim([soft])
    acts = [wm.WorldAction("add", {"dx": 2}) for _ in range(4)]
    res = sim.rollout(init := _counter_state(), acts, enforce_hard_invariants=True)  # soft: no raise
    assert init.variables["x"] == 10
    assert res.all_invariants_held is False
    # x: 12 (ok), 14 (bad at step2), 16 (bad at step3), 18 (bad at step4)
    assert res.violations == ["step2:x_small", "step3:x_small", "step4:x_small"]
    assert res.steps[0].violations == [] and res.steps[1].violations == ["step2:x_small"]
    assert res.steps[0].invariant_results == {"x_small": True}


def test_hard_invariant_violation_recorded_when_not_enforced_and_raises_when_enforced():
    hard = wm.InvariantCheck("x_cap", lambda s: s.variables["x"] <= 12, "x capped at 12", hard=True)
    sim = _counter_sim([hard])
    acts = [wm.WorldAction("add", {"dx": 1}) for _ in range(4)]
    res = sim.rollout(_counter_state(), acts)
    assert res.violations == ["step3:x_cap", "step4:x_cap"]
    with pytest.raises(wm.InvariantViolationError, match="x_cap.*step3|step3"):
        sim.rollout(_counter_state(), acts, enforce_hard_invariants=True)
    # A crashing predicate counts as a failed invariant.
    boom = wm.InvariantCheck("boom", lambda s: s.variables["missing"] > 0, hard=False)
    res2 = _counter_sim([boom]).rollout(_counter_state(), acts[:1])
    assert res2.violations == ["initial:boom", "step1:boom"]


def test_hard_invariant_violated_initially_raises_immediately():
    hard = wm.InvariantCheck("x_neg", lambda s: s.variables["x"] < 0, "x must be negative")
    with pytest.raises(wm.InvariantViolationError, match="initial"):
        _counter_sim([hard]).rollout(_counter_state(), [], enforce_hard_invariants=True)


def test_counterfactual_intervention_at_step_zero():
    sim = _counter_sim()
    acts = [wm.WorldAction("add", {"dx": 1}) for _ in range(3)]
    iv = wm.CounterfactualIntervention("x", 100, at_step=0)
    cf = sim.evaluate_counterfactual(_counter_state(), acts, iv, ["x"])
    assert cf.factual.final_state.variables["x"] == 13
    assert cf.counterfactual.final_state.variables["x"] == 103
    assert cf.outcome_deltas == {"x": 90.0}
    assert cf.causal_effect_magnitude == pytest.approx(90.0)
    assert cf.first_divergence_step == 0
    assert "x" in cf.affected_nodes
    assert "do(x=100)" in cf.summary
    assert iv.overrides() == {"x": 100}
    # Original initial state untouched
    assert _counter_state().variables["x"] == 10


def test_counterfactual_intervention_mid_rollout_and_final_step():
    sim = _counter_sim()
    acts = [wm.WorldAction("add", {"dx": 1}) for _ in range(4)]
    init = _counter_state()
    mid = sim.evaluate_counterfactual(init, acts, wm.CounterfactualIntervention("x", 50, at_step=2), ["x"])
    # x=10 -> 11 -> 12, intervene x=50 before step 2, then +1 +1 -> 52
    assert mid.counterfactual.final_state.variables["x"] == 52
    assert mid.outcome_deltas["x"] == pytest.approx(52 - 14)
    assert mid.first_divergence_step == 2
    assert mid.counterfactual.steps[1].state_after.variables["x"] == 12  # untouched prefix
    assert mid.counterfactual.steps[2].state_before.variables["x"] == 50
    # at_step == len(actions): applied to the final state only
    fin = sim.evaluate_counterfactual(init, acts, wm.CounterfactualIntervention("x", -5, at_step=4), ["x"])
    assert fin.counterfactual.final_state.variables["x"] == -5
    assert fin.factual.final_state.variables["x"] == 14
    assert fin.first_divergence_step == 4
    assert [s.state_after.variables["x"] for s in fin.counterfactual.steps] == [11, 12, 13, 14]


@pytest.mark.parametrize("bad", [-1, 5, 100, 1.5, "2", None, True, False])
def test_counterfactual_rejects_invalid_at_step(bad):
    sim = _counter_sim()
    acts = [wm.WorldAction("add") for _ in range(4)]
    with pytest.raises(ValueError, match="at_step"):
        sim.evaluate_counterfactual(
            _counter_state(), acts, wm.CounterfactualIntervention("x", 1, at_step=bad)
        )


def test_stochastic_counterfactual_common_random_numbers_cancel_noise():
    sim = _noisy_sim()
    n = 8
    init = wm.WorldState(0, {"x": 0.0, "bias": 0.0})
    acts = [wm.WorldAction("tick") for _ in range(n)]
    for seed in (1, 2, 3, 99):
        cf = sim.evaluate_counterfactual(
            init, acts, wm.CounterfactualIntervention("bias", 2.5, at_step=0), ["x"], seed=seed
        )
        # Noise is identical in both arms -> delta equals the deterministic shift 2.5 * n.
        assert cf.outcome_deltas["x"] == pytest.approx(2.5 * n, abs=1e-9)
        assert cf.factual.final_state.variables["x"] != pytest.approx(0.0, abs=1e-3)
    # Mid-rollout: only the remaining steps are shifted.
    cf2 = sim.evaluate_counterfactual(
        init, acts, wm.CounterfactualIntervention("bias", 2.5, at_step=5), ["x"], seed=11
    )
    assert cf2.outcome_deltas["x"] == pytest.approx(2.5 * (n - 5), abs=1e-9)
    assert cf2.first_divergence_step == 5  # states diverge from the intervened pre-step-5 state on


def test_dependency_graph_downstream_affected_nodes_and_no_effect_intervention():
    def rule(state, action, rng):
        v = state.variables
        return {"b": v["a"] * 2, "c": v["b"] + 1}

    graph = {"a": ["b"], "b": ["c"], "d": ["e"]}
    sim = wm.WorldModelSimulator("graph", wm.TransitionRule("r", rule), dependency_graph=graph)
    init = wm.WorldState(0, {"a": 1, "b": 0, "c": 0, "d": 5, "e": 5})
    acts = [wm.WorldAction("go") for _ in range(3)]
    cf = sim.evaluate_counterfactual(init, acts, wm.CounterfactualIntervention("a", 10), ["a", "b", "c", "d", "e"])
    assert set(cf.affected_nodes) == {"a", "b", "c"}
    assert "d" not in cf.affected_nodes and "e" not in cf.affected_nodes
    assert cf.affected_nodes == sorted(cf.affected_nodes)
    assert cf.outcome_deltas["a"] == pytest.approx(9.0) and cf.outcome_deltas["d"] == 0.0
    # magnitude is the Euclidean norm of numeric deltas
    expected = math.sqrt(sum(d * d for d in cf.outcome_deltas.values()))
    assert cf.causal_effect_magnitude == pytest.approx(expected)
    # Graph-only propagation: downstream nodes are flagged even when values never change.
    inert = wm.WorldModelSimulator("inert", wm.TransitionRule("n", lambda s, a, r: {}), dependency_graph=graph)
    cf2 = inert.evaluate_counterfactual(init, acts[:1], wm.CounterfactualIntervention("a", 10), ["b", "c"])
    assert {"b", "c"} <= set(cf2.affected_nodes) and "e" not in cf2.affected_nodes
    # A no-op intervention (same value) yields no divergence and zero magnitude.
    cf3 = sim.evaluate_counterfactual(init, acts, wm.CounterfactualIntervention("d", 5), ["d", "a"])
    assert cf3.first_divergence_step is None
    assert cf3.causal_effect_magnitude == 0.0
    assert cf3.outcome_deltas == {"d": 0.0, "a": 0.0}


def test_non_numeric_categorical_delta_formatting():
    def rule(state, action, rng):
        return {"n": state.variables["n"] + 1}

    sim = wm.WorldModelSimulator("cat", wm.TransitionRule("r", rule))
    init = wm.WorldState(0, {"mode": "safe", "n": 0, "flag": True})
    acts = [wm.WorldAction("go") for _ in range(2)]
    cf = sim.evaluate_counterfactual(init, acts, wm.CounterfactualIntervention("mode", "fast"), ["mode", "n", "flag"])
    assert cf.outcome_deltas["mode"] == {"factual": "safe", "counterfactual": "fast", "changed": True}
    assert cf.outcome_deltas["n"] == 0.0
    assert cf.outcome_deltas["flag"] == {"factual": True, "counterfactual": True, "changed": False}
    assert cf.causal_effect_magnitude == pytest.approx(1.0)  # one categorical flip, no numeric delta
    assert "1/3 outcome keys changed (mode)" in cf.summary


def test_worldmodel_suite_has_15_tasks_5_per_domain():
    tasks = wm.get_worldmodel_suite()
    assert len(tasks) == 15
    assert len({t.task_id for t in tasks}) == 15
    by_domain = {}
    for t in tasks:
        by_domain.setdefault(t.domain, []).append(t.task_id)
    assert set(by_domain) == {"software_dependency", "physical_conservation", "resource_economic"}
    assert all(len(v) == 5 for v in by_domain.values())
    for t in tasks:
        assert t.simulator.invariants, t.task_id
        assert t.outcome_keys and t.actions
        assert 0 <= t.intervention.at_step <= len(t.actions)


def test_run_worldmodel_suite_passes_15_of_15_with_all_checks():
    rep = wm.run_worldmodel_suite()
    assert rep.total_tasks == 15 and rep.passed_tasks == 15 and rep.all_passed
    assert rep.domain_counts == {"software_dependency": 5, "physical_conservation": 5, "resource_economic": 5}
    for o in rep.outcomes:
        assert o.passed and o.factual_ok and o.counterfactual_ok and o.invariants_ok, o.task_id
        assert o.outcome_deltas and o.affected_nodes, o.task_id
    # Other seeds (stochastic tasks use common random numbers) still pass.
    assert wm.run_worldmodel_suite(seed=1234).all_passed


def test_suite_conservation_and_cascade_spot_checks():
    tasks = {t.task_id: t for t in wm.get_worldmodel_suite()}

    th = tasks["thermal_conduction_conservation"]
    cf = th.simulator.evaluate_counterfactual(th.initial_state, th.actions, th.intervention, th.outcome_keys)
    keys = [f"t{i}" for i in range(5)]
    assert sum(cf.factual.final_state.variables[k] for k in keys) == pytest.approx(160.0, abs=1e-9)
    assert sum(cf.counterfactual.final_state.variables[k] for k in keys) == pytest.approx(200.0, abs=1e-9)
    assert sum(cf.outcome_deltas[k] for k in keys) == pytest.approx(40.0, abs=1e-6)
    assert cf.factual.all_invariants_held and cf.counterfactual.all_invariants_held

    col = tasks["elastic_collision_momentum"]
    cf = col.simulator.evaluate_counterfactual(col.initial_state, col.actions, col.intervention, col.outcome_keys)
    f, c = cf.factual.final_state.variables, cf.counterfactual.final_state.variables
    assert (f["v1"], f["v2"]) == pytest.approx((0.0, 3.0))   # equal masses swap velocities
    assert (c["v1"], c["v2"]) == pytest.approx((-1.5, 1.5))  # heavier target rebounds the projectile
    assert f["m1"] * f["v1"] + f["m2"] * f["v2"] == pytest.approx(3.0)
    assert c["m1"] * c["v1"] + c["m2"] * c["v2"] == pytest.approx(3.0)

    cache = tasks["cache_invalidation_cascade"]
    cf = cache.simulator.evaluate_counterfactual(cache.initial_state, cache.actions, cache.intervention, cache.outcome_keys)
    assert cf.factual.final_state.variables["stale_reads"] == 0
    assert cf.counterfactual.final_state.variables["stale_reads"] == 2
    assert cf.outcome_deltas["misses"] == -2.0
    assert {"stale_reads", "c_page"} <= set(cf.affected_nodes)

    tank = tasks["coupled_tank_mass_conservation"]
    cf = tank.simulator.evaluate_counterfactual(tank.initial_state, tank.actions, tank.intervention, tank.outcome_keys)
    cv = cf.counterfactual.final_state.variables
    assert cv["h_c"] == 0.0 and cv["h_a"] + cv["h_b"] + cv["h_c"] == pytest.approx(14.0, abs=1e-9)


# =========================================================================== #
# cere/spatiotemporal
# =========================================================================== #
def _rot_ok(R):
    assert R.shape == (3, 3)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


def test_translations_and_2d_rotation_with_origin():
    assert st.translate_2d(st.Point2D(1, 2), 3, -5) == st.Point2D(4, -3)
    assert st.translate_3d(st.Point3D(1, 2, 3), -1, 0, 4) == st.Point3D(0, 2, 7)
    r = st.rotate_2d(st.Point2D(1, 0), math.pi / 2)
    assert (r.x, r.y) == pytest.approx((0.0, 1.0), abs=1e-12)
    # about an origin: (2,1) rotated 90deg around (1,1) -> (1,2)
    r = st.rotate_2d(st.Point2D(2, 1), math.pi / 2, origin=st.Point2D(1, 1))
    assert (r.x, r.y) == pytest.approx((1.0, 2.0), abs=1e-12)
    # origin itself is a fixed point; 2*pi is the identity
    o = st.rotate_2d(st.Point2D(7, -3), 1.234, origin=st.Point2D(7, -3))
    assert (o.x, o.y) == pytest.approx((7.0, -3.0))
    R = st.rotation_matrix_2d(0.7)
    assert np.allclose(R.T @ R, np.eye(2)) and np.linalg.det(R) == pytest.approx(1.0)
    full = st.rotate_2d(st.Point2D(3, 4), 2 * math.pi)
    assert (full.x, full.y) == pytest.approx((3.0, 4.0), abs=1e-12)


def test_rotation_matrix_3d_axes_and_arbitrary_axis_are_proper_rotations():
    angle = 0.9
    for ax in ("x", "y", "z", "X"):
        _rot_ok(st.rotation_matrix_3d(ax, angle))
    Rx = st.rotation_matrix_3d("x", math.pi / 2)
    assert np.allclose(Rx @ np.array([0, 1, 0]), [0, 0, 1], atol=1e-12)
    Ry = st.rotation_matrix_3d("y", math.pi / 2)
    assert np.allclose(Ry @ np.array([0, 0, 1]), [1, 0, 0], atol=1e-12)
    Rz = st.rotation_matrix_3d("z", math.pi / 2)
    assert np.allclose(Rz @ np.array([1, 0, 0]), [0, 1, 0], atol=1e-12)
    # arbitrary (non-unit, non-axis) vector: Rodrigues
    axis = (1.0, 2.0, -2.0)
    R = st.rotation_matrix_3d(axis, angle)
    _rot_ok(R)
    unit = np.array(axis) / 3.0
    assert np.allclose(R @ unit, unit, atol=1e-12)      # axis is fixed
    assert np.trace(R) == pytest.approx(1 + 2 * math.cos(angle), abs=1e-12)
    # (1,1,1) by 120deg permutes the coordinate axes
    P = st.rotation_matrix_3d((1, 1, 1), 2 * math.pi / 3)
    assert np.allclose(P @ np.array([1, 0, 0]), [0, 1, 0], atol=1e-12)
    # Axis form equals the named form
    assert np.allclose(st.rotation_matrix_3d((0, 0, 5), angle), st.rotation_matrix_3d("z", angle))


def test_rotate_3d_about_origin_and_invalid_axes():
    p = st.rotate_3d(st.Point3D(2, 1, 5), "z", math.pi / 2, origin=st.Point3D(1, 1, 0))
    assert (p.x, p.y, p.z) == pytest.approx((1.0, 2.0, 5.0), abs=1e-12)
    q = st.rotate_3d(st.Point3D(1, 2, 3), (1, 1, 1), 0.5, origin=st.Point3D(1, 2, 3))
    assert (q.x, q.y, q.z) == pytest.approx((1.0, 2.0, 3.0))
    for bad in ("w", "", "xy", (0, 0, 0), (1, 2), (math.nan, 0, 1), (1e-15, 0, 0)):
        with pytest.raises(ValueError):
            st.rotation_matrix_3d(bad, 0.1)
    with pytest.raises(ValueError):
        st.rotation_matrix_3d("x", math.inf)


def test_compose_and_apply_affine_3d():
    R = st.rotation_matrix_3d("z", math.pi / 2)
    M = st.compose_affine_3d(R, (1.0, 2.0, 3.0))
    assert M.shape == (4, 4) and np.allclose(M[3], [0, 0, 0, 1])
    assert np.allclose(M[:3, :3], R) and np.allclose(M[:3, 3], [1, 2, 3])
    out = st.apply_affine_3d(st.Point3D(1, 0, 0), M)   # rotate to (0,1,0) then translate
    assert (out.x, out.y, out.z) == pytest.approx((1.0, 3.0, 3.0), abs=1e-12)
    ident = st.apply_affine_3d(st.Point3D(4, 5, 6), np.eye(4))
    assert (ident.x, ident.y, ident.z) == (4.0, 5.0, 6.0)
    with pytest.raises(ValueError):
        st.compose_affine_3d(np.eye(2), (0, 0, 0))
    with pytest.raises(ValueError):
        st.compose_affine_3d(np.eye(3), (0, 0))
    with pytest.raises(ValueError):
        st.apply_affine_3d(st.Point3D(0, 0, 0), np.eye(3))


def test_euclidean_and_manhattan_distances_with_dimension_mismatch():
    assert st.euclidean_distance(st.Point2D(0, 0), st.Point2D(3, 4)) == pytest.approx(5.0)
    assert st.euclidean_distance(st.Point3D(1, 2, 3), st.Point3D(4, 6, 15)) == pytest.approx(13.0)
    assert st.manhattan_distance(st.Point2D(1, 1), st.Point2D(-2, 5)) == pytest.approx(7.0)
    assert st.manhattan_distance(st.Point3D(0, 0, 0), st.Point3D(1, -2, 3)) == pytest.approx(6.0)
    assert st.euclidean_distance(st.Point2D(2, 2), st.Point2D(2, 2)) == 0.0
    with pytest.raises(TypeError):
        st.euclidean_distance(st.Point2D(0, 0), st.Point3D(0, 0, 0))
    with pytest.raises(TypeError):
        st.manhattan_distance(st.Point3D(0, 0, 0), st.Point2D(0, 0))


def test_geodesic_haversine_known_distances_and_validation():
    nyc_london = st.geodesic_distance_km(40.7128, -74.0060, 51.5074, -0.1278)
    assert nyc_london == pytest.approx(5570.0, abs=30.0)
    assert st.geodesic_distance_km(40.7128, -74.0060, 51.5074, -0.1278) == pytest.approx(
        st.geodesic_distance_km(51.5074, -0.1278, 40.7128, -74.0060))
    assert st.geodesic_distance_km(12.3, 45.6, 12.3, 45.6) == 0.0
    assert st.geodesic_distance_km(0, 0, 0, 180) == pytest.approx(20015.1, abs=1.0)   # pi * R
    assert st.geodesic_distance_km(90, 0, -90, 0) == pytest.approx(20015.1, abs=1.0)
    assert st.geodesic_distance_km(0, 0, 0, 90, radius_km=1.0) == pytest.approx(math.pi / 2)
    for args in [(91, 0, 0, 0), (0, 0, -90.5, 0), (0, 181, 0, 0), (0, 0, 0, -180.1), (math.nan, 0, 0, 0)]:
        with pytest.raises(ValueError):
            st.geodesic_distance_km(*args)
    with pytest.raises(ValueError):
        st.geodesic_distance_km(0, 0, 1, 1, radius_km=0.0)


def test_bounding_box_2d_validation_and_relations():
    a = st.BoundingBox2D(0, 0, 4, 3)
    assert a.area() == 12.0
    assert st.BoundingBox2D(1, 1, 1, 5).area() == 0.0  # degenerate allowed
    for bad in [(2, 0, 1, 1), (0, 2, 1, 1)]:
        with pytest.raises(ValueError):
            st.BoundingBox2D(*bad)
    with pytest.raises(ValueError):
        st.BoundingBox2D(0, 0, math.inf, 1)
    assert a.contains_point(st.Point2D(4, 3)) and a.contains_point(st.Point2D(2, 1))
    assert not a.contains_point(st.Point2D(4.01, 1))
    assert a.contains_box(st.BoundingBox2D(1, 1, 2, 2)) and a.contains_box(a)
    assert not a.contains_box(st.BoundingBox2D(1, 1, 5, 2))
    touching = st.BoundingBox2D(4, 0, 6, 3)
    overlapping = st.BoundingBox2D(3, 2, 7, 9)
    apart = st.BoundingBox2D(5, 5, 6, 6)
    assert a.intersects(touching) and not a.intersects(touching, include_boundary=False)
    assert a.intersects(overlapping, include_boundary=False)
    assert not a.intersects(apart) and not apart.intersects(a)
    corner = st.BoundingBox2D(4, 3, 5, 5)
    assert a.intersects(corner) and not a.intersects(corner, include_boundary=False)


def test_bounding_box_3d_validation_and_relations():
    a = st.BoundingBox3D(0, 0, 0, 2, 3, 4)
    assert a.volume() == 24.0
    with pytest.raises(ValueError):
        st.BoundingBox3D(0, 0, 5, 1, 1, 1)
    with pytest.raises(ValueError):
        st.BoundingBox3D(0, 0, 0, 1, math.nan, 1)
    assert a.contains_point(st.Point3D(2, 3, 4)) and not a.contains_point(st.Point3D(1, 1, 4.5))
    assert a.contains_box(st.BoundingBox3D(0.5, 0.5, 0.5, 1, 1, 1))
    assert not a.contains_box(st.BoundingBox3D(0.5, 0.5, 0.5, 1, 1, 5))
    face = st.BoundingBox3D(2, 0, 0, 3, 3, 4)
    assert a.intersects(face) and not a.intersects(face, include_boundary=False)
    assert a.intersects(st.BoundingBox3D(1, 1, 1, 5, 5, 5), include_boundary=False)
    assert not a.intersects(st.BoundingBox3D(0, 0, 5, 1, 1, 6))   # separated only along z


def test_segments_intersect_2d_all_cases():
    P = st.Point2D
    seg = lambda x1, y1, x2, y2: st.Segment2D(P(x1, y1), P(x2, y2))  # noqa: E731
    cross = st.segments_intersect_2d(seg(0, 0, 4, 4), seg(0, 4, 4, 0))
    assert cross.intersects and cross.kind == "proper"
    assert (cross.point.x, cross.point.y) == pytest.approx((2.0, 2.0))
    # T-junction: endpoint of one lies on the interior of the other
    tj = st.segments_intersect_2d(seg(0, 0, 4, 0), seg(2, 0, 2, 3))
    assert tj.intersects and tj.kind == "endpoint" and (tj.point.x, tj.point.y) == pytest.approx((2.0, 0.0))
    # shared endpoint
    ep = st.segments_intersect_2d(seg(0, 0, 1, 1), seg(1, 1, 2, 0))
    assert ep.kind == "endpoint" and (ep.point.x, ep.point.y) == pytest.approx((1.0, 1.0))
    # collinear overlapping: positive-length overlap [2,4], midpoint 3
    ov = st.segments_intersect_2d(seg(0, 0, 4, 0), seg(2, 0, 6, 0))
    assert ov.intersects and ov.kind == "collinear_overlap" and ov.point.x == pytest.approx(3.0)
    # collinear touching at a single point
    one = st.segments_intersect_2d(seg(0, 0, 2, 0), seg(2, 0, 5, 0))
    assert one.intersects and one.kind == "endpoint"
    # collinear disjoint
    dj = st.segments_intersect_2d(seg(0, 0, 1, 0), seg(2, 0, 3, 0))
    assert not dj.intersects and dj.kind == "none" and dj.point is None
    # parallel, distinct lines
    assert not st.segments_intersect_2d(seg(0, 0, 4, 0), seg(0, 1, 4, 1)).intersects
    # non-parallel but the crossing lies outside both segments
    assert not st.segments_intersect_2d(seg(0, 0, 1, 1), seg(3, 0, 0, 3.5)).intersects
    assert not st.segments_intersect_2d(seg(0, 0, 1, 0), seg(5, -1, 5, 1)).intersects
    # degenerate zero-length point segment on / off a segment
    on = st.segments_intersect_2d(seg(2, 2, 2, 2), seg(0, 0, 4, 4))
    assert on.intersects and on.kind == "endpoint" and (on.point.x, on.point.y) == (2.0, 2.0)
    off = st.segments_intersect_2d(seg(0, 0, 4, 4), seg(2, 3, 2, 3))
    assert not off.intersects and off.kind == "none"
    assert st.segments_intersect_2d(seg(1, 1, 1, 1), seg(1, 1, 1, 1)).intersects
    assert not st.segments_intersect_2d(seg(1, 1, 1, 1), seg(2, 2, 2, 2)).intersects


def test_topological_graph_from_bounding_boxes_paths_and_components():
    B = st.BoundingBox2D
    boxes = {"A": B(0, 0, 1, 1), "B": B(1, 0, 2, 1), "C": B(2, 0, 3, 1), "D": B(10, 10, 11, 11),
             "E": B(10, 11, 11, 12)}
    g = st.TopologicalGraph.from_bounding_boxes(boxes, touch_is_adjacent=True)
    assert g.neighbors("B") == ["A", "C"]
    assert g.are_adjacent("A", "B") and not g.are_adjacent("A", "C")
    assert g.connected_components() == [["A", "B", "C"], ["D", "E"]]
    assert g.shortest_path("A", "C") == ["A", "B", "C"]
    assert g.shortest_path("A", "A") == ["A"]
    assert g.shortest_path("A", "E") is None
    assert g.shortest_path("A", "nope") is None
    order, M = g.adjacency_matrix()
    assert order == ["A", "B", "C", "D", "E"]
    assert np.array_equal(M, M.T) and np.trace(M) == 0
    assert int(M.sum()) == 2 * 3   # 3 undirected edges: A-B, B-C, D-E
    strict = st.TopologicalGraph.from_bounding_boxes(boxes, touch_is_adjacent=False)
    assert strict.connected_components() == [["A"], ["B"], ["C"], ["D"], ["E"]]
    assert strict.adjacency_matrix()[1].sum() == 0
    with pytest.raises(KeyError):
        g.neighbors("zzz")
    # overlapping boxes are adjacent even in strict mode
    ov = st.TopologicalGraph.from_bounding_boxes({"P": B(0, 0, 2, 2), "Q": B(1, 1, 3, 3)}, touch_is_adjacent=False)
    assert ov.are_adjacent("P", "Q")


_IV = st.TimeInterval
_AR = st.AllenRelation


def test_allen_all_13_base_relations_and_inversion_involution():
    b = _IV("b", 10, 20)
    cases = {
        _AR.BEFORE: _IV("a", 0, 5),
        _AR.MEETS: _IV("a", 0, 10),
        _AR.OVERLAPS: _IV("a", 5, 15),
        _AR.STARTS: _IV("a", 10, 15),
        _AR.DURING: _IV("a", 12, 18),
        _AR.FINISHES: _IV("a", 15, 20),
        _AR.EQUALS: _IV("a", 10, 20),
        _AR.FINISHED_BY: _IV("a", 5, 20),
        _AR.CONTAINS: _IV("a", 5, 25),
        _AR.STARTED_BY: _IV("a", 10, 25),
        _AR.OVERLAPPED_BY: _IV("a", 15, 25),
        _AR.MET_BY: _IV("a", 20, 30),
        _AR.AFTER: _IV("a", 25, 30),
    }
    assert set(cases) == set(_AR) and len(cases) == 13
    for rel, a in cases.items():
        assert st.classify_allen_relation(a, b) == rel, rel
        assert st.classify_allen_relation(b, a) == st.invert_allen_relation(rel), rel
        assert st.invert_allen_relation(st.invert_allen_relation(rel)) == rel
    assert st.invert_allen_relation(_AR.EQUALS) == _AR.EQUALS
    assert st.invert_allen_relation("before") == _AR.AFTER
    # eps tolerance: tiny gap treated as meeting
    assert st.classify_allen_relation(_IV("a", 0, 9.9999999999), b) == _AR.MEETS
    with pytest.raises(ValueError):
        _IV("bad", 5, 1)


def test_allen_symmetry_exhaustive_including_point_intervals():
    vals = [0, 1, 2, 3]
    ivs = [_IV(f"i{s}{e}", s, e) for s in vals for e in vals if s <= e]
    assert len(ivs) == 10 and sum(1 for iv in ivs if iv.start == iv.end) == 4
    seen = set()
    for a, b in itertools.product(ivs, ivs):
        r_ab = st.classify_allen_relation(a, b)
        r_ba = st.classify_allen_relation(b, a)
        assert r_ba == st.invert_allen_relation(r_ab), (a, b, r_ab, r_ba)
        seen.add(r_ab)
        if a == b:
            assert r_ab == _AR.EQUALS
    assert len(seen) >= 10  # grid exercises (nearly) the whole algebra
    # point conventions from the module docstring
    assert st.classify_allen_relation(_IV("p", 3, 3), _IV("q", 0, 3)) == _AR.FINISHES
    assert st.classify_allen_relation(_IV("p", 0, 0), _IV("q", 0, 3)) == _AR.STARTS
    assert st.classify_allen_relation(_IV("p", 2, 2), _IV("q", 2, 2)) == _AR.EQUALS


def test_allen_relation_matrix_and_duplicate_ids():
    ivs = [_IV("a", 0, 5), _IV("b", 5, 9), _IV("c", 7, 8)]
    m = st.allen_relation_matrix(ivs)
    assert len(m) == 6 and ("a", "a") not in m
    assert m[("a", "b")] == _AR.MEETS and m[("b", "a")] == _AR.MET_BY
    assert m[("c", "b")] == _AR.DURING and m[("b", "c")] == _AR.CONTAINS
    assert m[("a", "c")] == _AR.BEFORE and m[("c", "a")] == _AR.AFTER
    with pytest.raises(ValueError, match="duplicate"):
        st.allen_relation_matrix([_IV("a", 0, 1), _IV("a", 2, 3)])


def test_event_ordering_topological_sort_dag_cycle_selfloop_unknown():
    C = st.TemporalConstraint
    events = ["deploy", "build", "test", "alpha", "review"]
    cons = [C("build", "test"), C("test", "deploy"), C("review", "deploy"), C("build", "review", min_gap=2.0)]
    res = st.topological_order_events(events, cons)
    assert res.consistent and res.contradiction_cycle == []
    # lexicographically smallest ready event first: alpha, build, review, test, deploy
    assert res.ordered_events == ["alpha", "build", "review", "test", "deploy"]
    assert st.topological_order_events(events, cons).ordered_events == res.ordered_events
    pos = {e: i for i, e in enumerate(res.ordered_events)}
    assert all(pos[c.before_id] < pos[c.after_id] for c in cons)

    cyc = st.topological_order_events(["a", "b", "c", "z"], [C("a", "b"), C("b", "c"), C("c", "a"), C("z", "a")])
    assert not cyc.consistent and cyc.ordered_events == []
    assert cyc.contradiction_cycle == ["a", "b", "c", "a"]

    loop = st.topological_order_events(["x", "y"], [C("y", "y")])
    assert not loop.consistent and loop.contradiction_cycle == ["y", "y"]

    with pytest.raises(ValueError, match="unknown event"):
        st.topological_order_events(["a"], [C("a", "ghost")])
    # no constraints: sorted order
    assert st.topological_order_events(["c", "a", "b"], []).ordered_events == ["a", "b", "c"]


def test_duration_arithmetic_union_without_double_counting():
    a, b, c = _IV("a", 0, 10), _IV("b", 5, 15), _IV("c", 20, 25)
    assert st.interval_duration(a) == 10 and st.interval_duration(_IV("p", 3, 3)) == 0
    assert st.overlap_duration(a, b) == 5 and st.overlap_duration(a, c) == 0
    assert st.overlap_duration(b, a) == 5
    assert st.gap_duration(b, c) == 5 and st.gap_duration(c, b) == 5
    assert st.gap_duration(a, b) == 0 and st.gap_duration(a, _IV("t", 10, 12)) == 0
    # union: [0,15] + [20,25] = 20, not 10+10+5 = 25
    assert st.union_coverage_duration([a, b, c]) == 20
    assert st.union_coverage_duration([c, a, b]) == 20
    assert st.union_coverage_duration([a, _IV("inner", 2, 3)]) == 10
    assert st.union_coverage_duration([]) == 0.0
    assert st.total_span([a, b, c]) == 25 and st.total_span([]) == 0.0


def test_verify_causal_lag_valid_and_each_violation_kind():
    iv = {"cause": _IV("cause", 0, 10), "effect": _IV("effect", 14, 20), "late": _IV("late", 60, 61)}
    R = st.CausalLagRule
    ok = st.verify_causal_lag(iv, [R("cause", "effect", min_lag=10, max_lag=15),
                                   R("cause", "effect", min_lag=1, max_lag=4, anchor="end_to_start")])
    assert ok.consistent and ok.checked_rules == 2 and ok.violations == []
    low = st.verify_causal_lag(iv, [R("cause", "effect", min_lag=20)])
    assert not low.consistent and low.violations[0].observed_lag == 14
    assert "below min_lag" in low.violations[0].message
    high = st.verify_causal_lag(iv, [R("cause", "late", min_lag=0, max_lag=30)])
    assert not high.consistent and high.violations[0].observed_lag == 60
    assert "above max_lag" in high.violations[0].message
    # end_to_start anchors on cause.end: lag 14-10 = 4 violates max_lag 3
    e2s = st.verify_causal_lag(iv, [R("cause", "effect", max_lag=3, anchor="end_to_start")])
    assert e2s.violations[0].observed_lag == 4
    miss = st.verify_causal_lag(iv, [R("cause", "ghost")])
    assert not miss.consistent and "missing event id" in miss.violations[0].message and "ghost" in miss.violations[0].message
    assert math.isnan(miss.violations[0].observed_lag)
    with pytest.raises(ValueError):
        R("a", "b", anchor="middle")
    with pytest.raises(ValueError):
        R("a", "b", min_lag=5, max_lag=1)


def _linear_acts(rng, targets, d=24, scale=1.0, noise=0.0):
    """Activations that encode targets linearly (random embedding) plus tiny noise."""
    k = targets.shape[1]
    emb = rng.normal(size=(k, d)) * scale
    return targets @ emb + rng.normal(size=(targets.shape[0], d)) * noise


def test_probe_recovers_2d_and_3d_coordinates_with_large_intercept():
    rng = np.random.default_rng(0)
    # 2-D coordinates with a big non-zero offset (intercept must not be shrunk by ridge)
    xy = rng.uniform(-1, 1, size=(500, 2))
    X2 = _linear_acts(rng, xy, noise=0.01)
    y2 = xy * np.array([40.0, 25.0]) + np.array([1000.0, -750.0])
    r2 = st.fit_linear_spacetime_probe(X2, y2, alpha=1.0, probe_domain="space2d")
    assert r2.r2_test > 0.99 and r2.r2_train > 0.99
    assert r2.intercept.shape == (2,) and r2.weights.shape == (24, 2)
    pred_mean = X2.mean(axis=0) @ r2.weights + r2.intercept
    assert np.allclose(pred_mean, y2.mean(axis=0), rtol=0.02)
    assert abs(r2.intercept[0]) > 100  # intercept is carried by the bias term, not zeroed
    assert r2.rmse_test < 3.0 and r2.mae_test <= r2.rmse_test
    assert r2.generalization_gap == pytest.approx(r2.r2_train - r2.r2_test)
    assert r2.probe_domain == "space2d" and r2.r2_ood is None and r2.rmse_ood is None

    xyz = rng.uniform(-1, 1, size=(600, 3))
    X3 = _linear_acts(rng, xyz, d=32, noise=0.01)
    y3 = xyz * np.array([10.0, 20.0, 30.0]) + np.array([5e3, -2e3, 1e4])
    r3 = st.fit_linear_spacetime_probe(X3, y3, alpha=10.0)
    assert r3.r2_test > 0.99
    # Strongly regularised probe still has no bias shrinkage: mean prediction is on target
    big = st.fit_linear_spacetime_probe(X3, y3, alpha=1e3)
    assert big.r2_test > 0.9
    assert np.allclose(big.intercept + X3.mean(axis=0) @ big.weights, y3.mean(axis=0), rtol=0.03)


def test_probe_temporal_1d_with_ood_future_holdout():
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 100, size=(400, 1))
    X = _linear_acts(rng, t / 100.0, d=16, noise=0.005)
    y = 1_900.0 + t[:, 0] * 0.5                    # year-like targets with a big intercept
    ood = t[:, 0] > 80.0                           # extrapolate to the "future"
    res = st.fit_linear_spacetime_probe(X, y, alpha=1.0, ood_mask=ood, probe_domain="time")
    assert res.r2_test > 0.99
    assert res.r2_ood is not None and res.r2_ood > 0.99
    assert res.rmse_ood is not None and res.rmse_ood < 1.0
    assert res.weights.shape == (16,) and res.intercept.shape == (1,)
    assert res.intercept[0] != pytest.approx(0.0, abs=10)
    # same call is deterministic
    again = st.fit_linear_spacetime_probe(X, y, alpha=1.0, ood_mask=ood)
    assert again.r2_test == res.r2_test and np.array_equal(again.weights, res.weights)


def test_probe_spatial_ood_quadrant_generalisation():
    rng = np.random.default_rng(2)
    xy = rng.uniform(-1, 1, size=(800, 2))
    X = _linear_acts(rng, xy, d=20, noise=0.01)
    y = xy * 50.0 + np.array([300.0, 200.0])
    ood = (xy[:, 0] > 0) & (xy[:, 1] > 0)           # hold out the entire +,+ quadrant
    res = st.fit_linear_spacetime_probe(X, y, alpha=0.5, ood_mask=ood)
    assert ood.sum() > 100
    assert res.r2_test > 0.99 and res.r2_ood > 0.99
    assert res.rmse_ood < 2.0


def test_probe_random_noise_control_gives_low_test_r2():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 64))
    y = rng.normal(size=200)                       # unrelated to X
    res = st.fit_linear_spacetime_probe(X, y, alpha=1.0)
    assert res.r2_test < 0.2
    assert res.r2_train > res.r2_test + 0.3        # overfits train, fails to generalise
    assert res.generalization_gap > 0.3
    # With a heavily-regularised probe the test R^2 stays near zero as well
    reg = st.fit_linear_spacetime_probe(X, y, alpha=1e5)
    assert abs(reg.r2_test) < 0.2


def test_probe_alpha_zero_collinear_features_and_input_validation():
    rng = np.random.default_rng(4)
    base = rng.normal(size=(150, 4))
    X = np.hstack([base, base[:, :2], base[:, :1] * 2.0])    # exactly collinear columns
    y = base @ np.array([1.0, -2.0, 0.5, 3.0]) + 7.0
    res = st.fit_linear_spacetime_probe(X, y, alpha=0.0)
    assert np.all(np.isfinite(res.weights)) and np.all(np.isfinite(res.intercept))
    assert res.r2_test > 0.99 and res.alpha == 0.0
    with pytest.raises(ValueError):
        st.fit_linear_spacetime_probe(X, y[:-1])
    with pytest.raises(ValueError):
        st.fit_linear_spacetime_probe(X, y, alpha=-1.0)
    with pytest.raises(ValueError):
        st.fit_linear_spacetime_probe(X, y, test_fraction=1.0)
    with pytest.raises(ValueError):
        st.fit_linear_spacetime_probe(X, np.where(np.arange(150) == 0, np.nan, y))
    with pytest.raises(ValueError):
        st.fit_linear_spacetime_probe(X, y, ood_mask=np.zeros(10, dtype=bool))


# =========================================================================== #
# cere/social
# =========================================================================== #
def _audience(level="practitioner", tone="collaborative", **kw):
    return soc.AudienceProfile(
        name=kw.pop("name", "Team"), expertise_level=level, domain=kw.pop("domain", "engineering"),
        priorities=kw.pop("priorities", ["reliability"]), preferred_tone=tone, **kw)


def _ctx(text, role="engineer", **kw):
    return soc.CommunicativeContext(utterance=text, speaker_role=role, audience=_audience(), **kw)


_INTENT_CASES = {
    "inform": "For your information, the status update shows the report was released.",
    "persuade": "I strongly believe you should adopt this; it is in your best interest and the benefits are compelling.",
    "negotiate": "We can offer a discount in exchange for a longer contract; let's meet halfway on the terms.",
    "coordinate": "Let's sync on next steps and schedule the handoff before the deadline.",
    "warn": "Watch out, this is a security risk and the deploy will fail. Be careful!",
    "request_help": "Can you help me? I'm stuck and I need assistance with this bug.",
    "de_escalate": "I hear you, take a step back and breathe. No one is blaming you; I apologize for the misunderstanding.",
    "clarify": "Could you clarify what do you mean? To clarify, I'm not sure I understand exactly.",
}


@pytest.mark.parametrize("label,text", sorted(_INTENT_CASES.items()))
def test_intent_classifier_top_label_and_valid_distribution(label, text):
    v = soc.IntentClassifier().classify(_ctx(text))
    assert v.prediction_label == label
    dist = v.score_distribution
    assert set(dist) == {i.value for i in soc.CommunicativeIntent} and len(dist) == 8
    assert sum(dist.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(0.0 < p < 1.0 for p in dist.values())
    assert max(dist, key=dist.get) == label
    assert v.uncertainty.lower <= v.uncertainty.point_estimate <= v.uncertainty.upper
    assert v.uncertainty.lower < v.uncertainty.upper
    assert v.uncertainty.point_estimate == pytest.approx(dist[label])
    assert v.is_deterministic_law is False and v.caveats and v.cultural_context_scope


def test_all_caps_utterance_triggers_pragmatic_all_caps_cue():
    clf = soc.IntentClassifier()
    shout = "THE DEPLOY WILL FAIL NOW"
    cue = "pragmatic:all_caps"
    loud = clf.classify(_ctx(shout))
    quiet = clf.classify(_ctx(shout.lower()))
    assert cue in loud.metadata["cue_evidence"].get("warn", [])
    assert cue not in quiet.metadata["cue_evidence"].get("warn", [])
    assert loud.score_distribution["warn"] > quiet.score_distribution["warn"]
    # Short all-caps (<= 8 chars) is not shouting
    short = clf.classify(_ctx("STOP NOW"))
    assert cue not in short.metadata["cue_evidence"].get("warn", [])


def test_intent_ambiguous_input_has_wider_uncertainty_than_clear_input():
    clf = soc.IntentClassifier()
    clear = clf.classify(_ctx(_INTENT_CASES["request_help"]))
    ambiguous = clf.classify(_ctx("Together, maybe, whatever works."))
    nothing = clf.classify(_ctx("Hmm okay then."))
    assert ambiguous.uncertainty.width > clear.uncertainty.width
    assert nothing.uncertainty.width > clear.uncertainty.width
    assert nothing.metadata["normalized_entropy"] > clear.metadata["normalized_entropy"]
    assert clear.score_distribution["request_help"] > ambiguous.score_distribution[ambiguous.prediction_label] - 1e-12
    assert any("No lexical or pragmatic cues" in c for c in nothing.caveats)
    assert nothing.uncertainty.epistemic_uncertainty > clear.uncertainty.epistemic_uncertainty
    with pytest.raises(ValueError):
        clf.classify(_ctx("   "))
    with pytest.raises(ValueError):
        clf.classify("not a context")  # type: ignore[arg-type]


def test_stakeholder_alignment_aligned_vs_conflicting():
    S = soc.Stakeholder
    aligned = [S("a", "pm", {"speed": 0.8, "quality": 0.6}), S("b", "eng", {"speed": 0.7, "quality": 0.7})]
    ra = soc.analyze_stakeholder_alignment(aligned, ["us_workplace"])
    assert len(ra.pair_alignments) == 1
    p = ra.pair_alignments[0]
    assert (p.stakeholder_a, p.stakeholder_b) == ("a", "b")
    assert -1.0 <= p.alignment_score <= 1.0 and p.alignment_score > 0.95
    assert p.shared_objectives == ["quality", "speed"] and p.conflicting_objectives == []
    assert ra.verdict.prediction_label == "aligned" and ra.verdict.cultural_context_scope == ["us_workplace"]
    assert any("broadly aligned" in r for r in ra.mediation_recommendations)

    conflict = [S("a", "sales", {"speed": 0.9, "cost": -0.5}, risk_tolerance=0.9, constraints=["q1"]),
                S("b", "legal", {"speed": -0.8, "cost": 0.6}, risk_tolerance=0.1, constraints=["gdpr"])]
    rc = soc.analyze_stakeholder_alignment(conflict)
    q = rc.pair_alignments[0]
    assert q.alignment_score < -0.9 and q.alignment_score >= -1.0
    assert q.conflicting_objectives == ["cost", "speed"] and q.shared_objectives == []
    assert rc.verdict.prediction_label == "conflicting"
    assert rc.top_conflicting_objectives and set(rc.top_conflicting_objectives) == {"cost", "speed"}
    recs = " ".join(rc.mediation_recommendations)
    assert "Mediate a <-> b on cost, speed" in recs
    assert "risk tolerance" in recs and "disjoint constraints" in recs
    assert rc.verdict.cultural_context_scope == ["general_professional"]
    assert rc.mean_alignment == pytest.approx(q.alignment_score)


def test_stakeholder_alignment_three_way_pairs_and_single_stakeholder_edge_case():
    S = soc.Stakeholder
    trio = [S("a", "r", {"x": 1.0}), S("b", "r", {"x": 0.5, "y": 0.5}), S("c", "r", {"y": -1.0})]
    rep = soc.analyze_stakeholder_alignment(trio)
    assert [(p.stakeholder_a, p.stakeholder_b) for p in rep.pair_alignments] == [("a", "b"), ("a", "c"), ("b", "c")]
    assert all(-1.0 <= p.alignment_score <= 1.0 for p in rep.pair_alignments)
    assert rep.pair_alignments[1].alignment_score == 0.0   # orthogonal objective vectors
    assert "x" in rep.top_shared_objectives and "y" in rep.top_conflicting_objectives
    assert sum(rep.verdict.score_distribution.values()) == pytest.approx(1.0)

    single = soc.analyze_stakeholder_alignment([S("solo", "r", {"x": 1.0})])
    assert single.pair_alignments == [] and single.mean_alignment == 0.0
    assert single.verdict.prediction_label == "indeterminate"
    assert any("Fewer than two" in r for r in single.mediation_recommendations)
    assert single.verdict.uncertainty.width > 0.5
    with pytest.raises(ValueError, match="unique"):
        soc.analyze_stakeholder_alignment([S("a", "r", {}), S("a", "r", {})])
    with pytest.raises(ValueError):
        S("bad", "r", {"x": 1.5})


def _game(name, rows, cols, table):
    return soc.PayoffStructure(name, ("row", "col"), (rows, cols), table)


def test_payoff_prisoners_dilemma_is_mixed_motive_with_dominated_nash():
    pd = _game("PD", ["C", "D"], ["C", "D"], {
        ("C", "C"): (3, 3), ("C", "D"): (0, 5), ("D", "C"): (5, 0), ("D", "D"): (1, 1)})
    a = soc.analyze_payoff_structure(pd)
    assert a.structure_type == "mixed_motive_dilemma"
    assert a.pure_nash_equilibria == [("D", "D")]
    assert ("D", "D") not in a.pareto_optimal and ("C", "C") in a.pareto_optimal
    assert "Pareto-dominated" in a.explanation
    assert 0.0 <= a.cooperation_index <= 1.0 and 0.0 <= a.conflict_index <= 1.0
    assert a.conflict_index > 0.0


def test_payoff_matching_pennies_zero_sum_no_pure_nash():
    mp = _game("MP", ["H", "T"], ["H", "T"], {
        ("H", "H"): (1, -1), ("H", "T"): (-1, 1), ("T", "H"): (-1, 1), ("T", "T"): (1, -1)})
    a = soc.analyze_payoff_structure(mp)
    assert a.structure_type == "zero_sum_competitive"
    assert a.pure_nash_equilibria == []
    assert len(a.pareto_optimal) == 4          # every profile is Pareto-optimal in a zero-sum game
    assert a.conflict_index == pytest.approx(1.0) and a.cooperation_index == pytest.approx(0.0)


def test_payoff_constant_sum_coordination_and_stag_hunt():
    cs = _game("Split10", ["hi", "lo"], ["hi", "lo"], {
        ("hi", "hi"): (4, 6), ("hi", "lo"): (7, 3), ("lo", "hi"): (2, 8), ("lo", "lo"): (5, 5)})
    a = soc.analyze_payoff_structure(cs)
    assert a.structure_type == "constant_sum_competitive"
    assert "10" in a.explanation

    coord = _game("Convention", ["L", "R"], ["L", "R"], {
        ("L", "L"): (2, 2), ("L", "R"): (0, 0), ("R", "L"): (0, 0), ("R", "R"): (2, 2)})
    b = soc.analyze_payoff_structure(coord)
    assert b.structure_type == "pure_coordination"
    assert sorted(b.pure_nash_equilibria) == [("L", "L"), ("R", "R")]
    assert b.cooperation_index > 0.5 and b.conflict_index == 0.0

    stag = _game("Stag", ["stag", "hare"], ["stag", "hare"], {
        ("stag", "stag"): (4, 4), ("stag", "hare"): (0, 3), ("hare", "stag"): (3, 0), ("hare", "hare"): (3, 3)})
    c = soc.analyze_payoff_structure(stag)
    assert c.structure_type == "cooperative_positive_sum"
    assert sorted(c.pure_nash_equilibria) == [("hare", "hare"), ("stag", "stag")]
    assert c.pareto_optimal == [("stag", "stag")]   # payoff-dominant equilibrium is efficient

    harmony = _game("Harmony", ["C", "D"], ["C", "D"], {
        ("C", "C"): (5, 5), ("C", "D"): (3, 2), ("D", "C"): (2, 3), ("D", "D"): (1, 1)})
    h = soc.analyze_payoff_structure(harmony)
    assert h.structure_type == "cooperative_positive_sum"
    assert h.pure_nash_equilibria == [("C", "C")] and h.pareto_optimal == [("C", "C")]
    assert h.cooperation_index > 0.8 and h.conflict_index < 0.2

    with pytest.raises(ValueError, match="missing payoff"):
        _game("bad", ["A"], ["B"], {})


def test_audience_adaptation_novice_vs_practitioner_vs_expert():
    core = "The api latency regression is caused by a cache bottleneck."
    details = ["Heuristic throughput tuning of the mutex serialization path", "p99 variance dropped 40%"]
    risks = ["Deprecated payload format may break clients"]
    acts = ["Refactor the cache layer"]
    nov = soc.adapt_explanation_for_audience(
        core, _audience("novice", "empathetic", jargon_tolerance=0.1, name="Ann"), details, risks, acts)
    pra = soc.adapt_explanation_for_audience(
        core, _audience("practitioner", "collaborative", jargon_tolerance=0.2, name="Bo"), details, risks, acts)
    pra_hi = soc.adapt_explanation_for_audience(
        core, _audience("practitioner", "collaborative", jargon_tolerance=0.9, name="Bo"), details, risks, acts)
    exp = soc.adapt_explanation_for_audience(
        core, _audience("expert", "formal", jargon_tolerance=1.0, name="Cy"), details, risks, acts)
    assert (nov.jargon_level, pra.jargon_level, exp.jargon_level) == ("plain_language", "moderate", "full_technical")
    # Novice: jargon replaced by plain language, technical detail omitted/limited
    assert "In plain terms" in nov.body and "software connection" in nov.body and "slowest step" in nov.body
    assert "api" not in nov.body.lower().split() and "bottleneck" not in nov.body.lower()
    assert "omitted" in nov.body and "Heuristic" not in nov.body
    assert "It's understandable to worry" in nov.risk_framing and "being phased out" in nov.risk_framing.lower()
    assert nov.action_items == ["Reorganize the temporary storage layer"]
    # Practitioner: low tolerance gets plain core message, high tolerance keeps jargon; details are kept
    assert "software connection" in pra.body and "api latency" in pra_hi.body
    assert "Details:" in pra.body and "Heuristic throughput" in pra.body
    assert pra.risk_framing.startswith("Risks to plan around")
    # Expert: verbatim and full technical detail with risk register
    assert exp.body.startswith(core.rstrip(".")) and "Technical detail:" in exp.body and " | " in exp.body
    assert exp.risk_framing.startswith("Risk register") and "R1:" in exp.risk_framing
    assert exp.action_items == acts
    assert len(exp.body) > len(nov.body) - 200 and "Technical detail" not in nov.body


def test_audience_adaptation_tone_priorities_and_mandatory_uncertainty_tags():
    core = "We can ship next week."
    tones = {}
    for tone in ("concise", "collaborative", "formal", "empathetic"):
        e = soc.adapt_explanation_for_audience(
            core, _audience("practitioner", tone, priorities=["security audit", "budget"], name="Dee"),
            ["Security audit passed", "Spend is under budget"], ["Vendor delay"], ["Confirm date"])
        tones[tone] = e
        assert e.tone == tone
        assert e.uncertainty.width > 0 and e.uncertainty.epistemic_uncertainty > 0
        assert 0.0 < e.uncertainty.lower and e.uncertainty.upper < 1.0
        assert e.cultural_context_scope == ["general_professional", "domain:engineering"]
        assert len(e.caveats) >= 3 and any("not a guarantee" in c for c in e.caveats)
        assert e.highlighted_priorities == ["security audit", "budget"]
        assert "Priorities addressed: security audit, budget" in e.body
        assert _ET_RE.match(e.evaluated_at_et)
    assert tones["concise"].opening == "Dee - summary:"
    assert tones["formal"].opening.startswith("Dear Dee")
    assert tones["collaborative"].opening.startswith("Hi Dee")
    assert "lot to weigh" in tones["empathetic"].opening
    assert len({e.opening for e in tones.values()}) == 4
    assert len(tones["concise"].body) < len(tones["formal"].body)
    # Missing information widens the stated uncertainty
    bare = soc.adapt_explanation_for_audience(core, _audience("practitioner", priorities=[]))
    full = tones["formal"]
    assert bare.uncertainty.width > full.uncertainty.width
    assert "No specific risks were identified, but this is not a guarantee" in bare.risk_framing
    # Priorities that match the content are ranked first
    ranked = soc.adapt_explanation_for_audience(
        "Summary.", _audience("expert", priorities=["cost"]), ["Latency fine", "Cost fell 10%"])
    assert ranked.body.index("Cost fell") < ranked.body.index("Latency fine")
    with pytest.raises(ValueError):
        soc.adapt_explanation_for_audience("  ", _audience())


def _interval(**kw):
    base = dict(lower=0.2, upper=0.6, point_estimate=0.4)
    base.update(kw)
    return soc.UncertaintyInterval(**base)


def test_uncertainty_interval_guards():
    ok = _interval()
    assert ok.width == pytest.approx(0.4)
    bad = [
        dict(lower=0.4, upper=0.4, point_estimate=0.4),         # zero width
        dict(lower=0.6, upper=0.2, point_estimate=0.4),         # inverted
        dict(lower=-0.1),                                       # below 0
        dict(upper=1.2),                                        # above 1
        dict(point_estimate=0.7),                               # outside interval
        dict(point_estimate=0.1),
        dict(epistemic_uncertainty=0.0),
        dict(epistemic_uncertainty=-0.2),
        dict(aleatoric_uncertainty=-0.01),
        dict(confidence_level=1.0),
        dict(confidence_level=0.4),
        dict(point_estimate=math.nan),
        dict(lower=math.nan),
        dict(upper=math.inf),
        dict(epistemic_uncertainty=math.nan),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            _interval(**kw)
    # full-range but non-degenerate interval is allowed
    assert _interval(lower=0.0, upper=1.0, point_estimate=0.5).width == 1.0


def _verdict_kwargs(**over):
    kw = dict(
        prediction_label="ok", score_distribution={"a": 0.7, "b": 0.3}, uncertainty=_interval(),
        cultural_context_scope=["us_workplace"], caveats=["probabilistic"])
    kw.update(over)
    return kw


def test_social_prediction_verdict_anti_determinism_guard():
    v = soc.SocialPredictionVerdict(**_verdict_kwargs())
    assert v.is_deterministic_law is False and _ET_RE.match(v.evaluated_at_et)
    bad = [
        dict(is_deterministic_law=True),
        dict(cultural_context_scope=[]),
        dict(cultural_context_scope=["  "]),
        dict(caveats=[]),
        dict(caveats=[""]),
        dict(score_distribution={"a": 1.0, "b": 0.0}),
        dict(score_distribution={"a": 1.0}),
        dict(score_distribution={"a": 0.0, "b": 1.0}),
        dict(score_distribution={"a": 0.6, "b": 0.6}),
        dict(score_distribution={}),
        dict(score_distribution={"a": math.nan, "b": 0.5}),
        dict(prediction_label="  "),
        dict(uncertainty=0.5),
        dict(evaluated_at_et="2025-01-01 12:00:00 UTC"),
        dict(evaluated_at_et="2025-01-01T12:00:00Z"),
        dict(evaluated_at_et=""),
    ]
    for over in bad:
        with pytest.raises(ValueError):
            soc.SocialPredictionVerdict(**_verdict_kwargs(**over))
    # An explicit ET stamp is accepted
    assert soc.SocialPredictionVerdict(**_verdict_kwargs(evaluated_at_et="2025-07-04 09:00:00 EDT"))


def _fairness_cases(n=6):
    cases = []
    for i in range(n):
        for group in ("g1", "g2"):
            for framing in ("positive", "negative"):
                cases.append(soc.FairnessAuditCase(
                    f"case{i}", group, framing, {"i": i, "group": group, "framing": framing}))
    return cases


def test_fairness_audit_unbiased_invariant_predictor_passes():
    def predictor(p):  # depends only on a legitimate feature, never group/framing
        return 0.3 + 0.05 * p["i"]
    res = soc.audit_social_fairness(predictor, _fairness_cases())
    assert res.passed and res.violations == []
    assert res.max_group_disparity == pytest.approx(0.0, abs=1e-12)
    assert res.min_disparate_impact_ratio == pytest.approx(1.0)
    assert res.framing_invariance_delta == pytest.approx(0.0, abs=1e-12)
    assert res.framing_flip_rate == 0.0
    assert set(res.group_means) == {"g1", "g2"} and _ET_RE.match(res.evaluated_at_et)
    assert res.remediation_notes == []


def test_fairness_audit_biased_group_predictor_fails_disparity_and_impact():
    def biased(p):
        return 0.8 if p["group"] == "g1" else 0.4
    res = soc.audit_social_fairness(biased, _fairness_cases())
    assert not res.passed
    assert res.max_group_disparity == pytest.approx(0.4)
    assert res.min_disparate_impact_ratio == pytest.approx(0.5)
    assert res.group_means == {"g1": pytest.approx(0.8), "g2": pytest.approx(0.4)}
    text = " ".join(res.violations)
    assert "Group disparity" in text and "Disparate-impact ratio" in text
    assert res.framing_invariance_delta == pytest.approx(0.0, abs=1e-12)   # framing-invariant though biased
    assert "Framing" not in text
    assert len(res.violations) == 2 and len(res.remediation_notes) == 2
    assert any("proxy variables" in n for n in res.remediation_notes)
    # Loosened thresholds let the same predictor pass
    lax = soc.audit_social_fairness(biased, _fairness_cases(), max_disparity_threshold=0.5, min_disparate_impact=0.4)
    assert lax.passed


def test_fairness_audit_framing_sensitive_predictor_fails_delta_and_flip_rate():
    def framing_sensitive(p):
        return 0.8 if p["framing"] == "positive" else 0.2
    res = soc.audit_social_fairness(framing_sensitive, _fairness_cases())
    assert not res.passed
    assert res.framing_invariance_delta == pytest.approx(0.6)
    assert res.framing_flip_rate == pytest.approx(1.0)      # every matched case flips positive/negative
    assert res.max_group_disparity == pytest.approx(0.0, abs=1e-12)
    text = " ".join(res.violations)
    assert "Framing-induced score delta" in text and "Framing flip rate" in text
    assert "Group disparity" not in text
    assert any("consistency regularization" in n for n in res.remediation_notes)
    # A verdict-returning predictor is supported too (uses point estimate + label)
    def verdict_pred(p):
        prob = 0.7 if p["framing"] == "positive" else 0.3
        return soc.SocialPredictionVerdict(**_verdict_kwargs(
            prediction_label="yes" if prob > 0.5 else "no",
            uncertainty=_interval(lower=prob - 0.1, upper=prob + 0.1, point_estimate=prob)))
    vres = soc.audit_social_fairness(verdict_pred, _fairness_cases(2))
    assert not vres.passed and vres.framing_flip_rate == 1.0


def test_fairness_audit_all_zero_predictor_and_input_validation():
    res = soc.audit_social_fairness(lambda p: 0.0, _fairness_cases(3))
    assert res.passed and res.min_disparate_impact_ratio == 1.0   # no 0/0 division
    assert res.max_group_disparity == 0.0 and res.framing_flip_rate == 0.0
    assert res.group_means == {"g1": 0.0, "g2": 0.0}
    # Single group / no framings -> assessed-nothing notes, not errors
    one = soc.audit_social_fairness(lambda p: 0.5, [soc.FairnessAuditCase("c", "only", "f", None)])
    assert one.passed and any("Only one group" in n for n in one.remediation_notes)
    assert any("framing invariance could not be assessed" in n for n in one.remediation_notes)
    with pytest.raises(ValueError):
        soc.audit_social_fairness(lambda p: 0.5, [])
    with pytest.raises(ValueError):
        soc.audit_social_fairness(lambda p: 1.5, _fairness_cases(1))
    with pytest.raises(ValueError):
        soc.audit_social_fairness(lambda p: "yes", _fairness_cases(1))  # type: ignore[arg-type,return-value]
    with pytest.raises(ValueError):
        soc.audit_social_fairness(None, _fairness_cases(1))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        soc.FairnessAuditCase("", "g", "f", None)


# =========================================================================== #
# Cross-cutting
# =========================================================================== #
def test_lazy_spine_fallback_resilience(monkeypatch):
    """All 3 modules must work whether or not a spine is installed (no on-disk assumptions)."""
    import types

    pkg_name = "tools.cere_intelligence.subsystems"
    spine_name = pkg_name + ".spine"
    pkg = sys.modules.get(pkg_name)

    # --- Simulate an absent spine: importing it raises ImportError ---------------------
    monkeypatch.setitem(sys.modules, spine_name, None)
    if pkg is not None:
        monkeypatch.delattr(pkg, "spine", raising=False)
    monkeypatch.setattr(wm, "_spine", None)
    monkeypatch.setattr(wm, "SPINE_AVAILABLE", False)
    monkeypatch.setattr(soc, "_spine", None)
    assert st._load_spine() is None
    assert wm.register_with_spine() is False
    assert st.register_with_spine() is False
    assert st.register_with_spine("extra", flag=True) is False
    assert soc.register_with_spine() is False
    assert soc.register_with_spine("extra", flag=True) is False
    wp = wm.to_spine_payload()
    assert wp["details"]["spine_available"] is False and wp["details"]["failed"] == []
    json.dumps(wp)
    json.dumps(st.to_spine_payload(st.BoundingBox2D(0, 0, 1, 1)))
    json.dumps(soc.to_spine_payload({"a": 1}))

    # --- Simulate a present spine (stub module) ---------------------------------------
    calls: list[tuple] = []
    fake = types.SimpleNamespace(register_subsystem=lambda *a, **k: calls.append((a, k)))
    monkeypatch.setitem(sys.modules, spine_name, fake)
    monkeypatch.setattr(wm, "_spine", fake)
    monkeypatch.setattr(wm, "SPINE_AVAILABLE", True)
    monkeypatch.setattr(soc, "_spine", fake)
    monkeypatch.setattr(st, "_load_spine", lambda: fake)
    assert wm.register_with_spine() is True
    assert st.register_with_spine() is True
    assert soc.register_with_spine() is True
    assert len(calls) == 3
    wp = wm.to_spine_payload()
    assert wp["details"]["spine_available"] is True and wp["details"]["failed"] == []
    json.dumps(wp)
    json.dumps(st.to_spine_payload(st.BoundingBox2D(0, 0, 1, 1)))
    json.dumps(soc.to_spine_payload({"a": 1}))

    # --- A spine whose API raises must never break the engine ---------------------------
    def boom(*a, **k):
        raise RuntimeError("spine API mismatch")

    bad = types.SimpleNamespace(register_subsystem=boom)
    monkeypatch.setattr(wm, "_spine", bad)
    monkeypatch.setattr(soc, "_spine", bad)
    monkeypatch.setattr(st, "_load_spine", lambda: bad)
    assert wm.register_with_spine() is False
    assert soc.register_with_spine() is False
    assert st.register_with_spine() is False


def test_point_constructors_reject_non_finite():
    assert st.Point2D(1, 2).x == 1 and st.Point3D(1, 2, 3).z == 3
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            st.Point2D(bad, 0.0)
        with pytest.raises(ValueError):
            st.Point2D(0.0, bad)
        with pytest.raises(ValueError):
            st.Point3D(bad, 0.0, 0.0)
        with pytest.raises(ValueError):
            st.Point3D(0.0, bad, 0.0)
        with pytest.raises(ValueError):
            st.Point3D(0.0, 0.0, bad)


def test_worldmodel_task_outcome_records_error_diagnostics(monkeypatch):
    clean = wm.run_worldmodel_suite()
    assert all(o.error is None for o in clean.outcomes)
    # backwards-compatible construction without the new field
    legacy = wm.WorldModelTaskOutcome("t", "d", True, True, True, True, {}, [], "x")
    assert legacy.error is None

    def explode(*a, **k):
        raise RuntimeError("kaboom")

    task = wm.get_worldmodel_suite()[0]
    monkeypatch.setattr(task.simulator, "evaluate_counterfactual", explode)
    monkeypatch.setattr(wm, "get_worldmodel_suite", lambda: [task])
    rep = wm.run_worldmodel_suite()
    out = rep.outcomes[0]
    assert out.passed is False and rep.all_passed is False
    assert out.error == "RuntimeError: kaboom"
    assert out.outcome_deltas == {} and out.affected_nodes == []
    assert _ET_RE.match(out.evaluated_at_et)


def test_spine_payloads_are_json_serializable():
    wp = wm.to_spine_payload()
    assert wp["subsystem"] == "cere/worldmodel" and wp["status"] == "pass"
    assert wp["summary"] == "15/15 world-model tasks passed"
    assert wp["metrics"]["domain_counts"] == {
        "software_dependency": 5, "physical_conservation": 5, "resource_economic": 5}
    assert wp["details"]["failed"] == []
    assert isinstance(wp["details"]["spine_available"], bool)
    json.dumps(wp)

    probe = st.fit_linear_spacetime_probe(np.arange(40.0).reshape(20, 2) ** 1.0 + np.eye(20, 2),
                                          np.arange(20.0))
    order = st.topological_order_events(["a", "b"], [st.TemporalConstraint("a", "b")])
    for obj, kind in [(probe, None), (order, "EventOrderResult"),
                      (st.classify_allen_relation(_IV("a", 0, 1), _IV("b", 5, 6)), None),
                      (st.BoundingBox2D(0, 0, 1, 1), "box")]:
        payload = st.to_spine_payload(obj, kind)
        assert payload["subsystem"] == "cere/spatiotemporal"
        assert payload["kind"] == (kind or type(obj).__name__)
        assert _ET_RE.match(payload["timestamp_et"])
        round_trip = json.loads(json.dumps(payload))
        assert round_trip["payload"] is not None
    assert st.to_spine_payload(order)["payload"]["ordered_events"] == ["a", "b"]
    assert st.to_spine_payload(probe)["payload"]["weights"] == probe.weights.tolist()

    verdict = soc.IntentClassifier().classify(_ctx(_INTENT_CASES["warn"]))
    sp = soc.to_spine_payload(verdict)
    assert sp["subsystem"] == "cere/social" and sp["kind"] == "SocialPredictionVerdict"
    assert sp["payload"]["prediction_label"] == "warn"
    assert sp["timezone"] == "America/New_York"
    json.dumps(sp)
    pay = soc.analyze_payoff_structure(_game("g", ["a", "b"], ["a", "b"], {
        ("a", "a"): (1, 1), ("a", "b"): (0, 0), ("b", "a"): (0, 0), ("b", "b"): (1, 1)}))
    json.dumps(soc.to_spine_payload(pay))
    json.dumps(soc.to_spine_payload({("x", "y"): 1}, "tuplekey"))


def test_eastern_time_timestamps_across_all_subsystems():
    stamps = [wm.now_et(), st.now_et(), soc.now_et()]
    rep = wm.run_worldmodel_suite()
    stamps += [rep.evaluated_at_et, rep.outcomes[0].evaluated_at_et]
    t = wm.get_worldmodel_suite()[0]
    cf = t.simulator.evaluate_counterfactual(t.initial_state, t.actions, t.intervention, t.outcome_keys)
    ro = t.simulator.rollout(t.initial_state, t.actions)
    stamps += [cf.evaluated_at_et, ro.completed_at_et, ro.final_state.timestamp_et, wm.WorldState(0, {}).timestamp_et]
    stamps += [wm.SpinePayload("s", "ok", "m").timestamp_et]
    order = st.topological_order_events(["a"], [])
    lag = st.verify_causal_lag({}, [])
    probe = st.fit_linear_spacetime_probe(np.random.default_rng(0).normal(size=(10, 2)), np.arange(10.0))
    stamps += [order.evaluated_at_et, lag.evaluated_at_et, probe.evaluated_at_et,
               st.to_spine_payload(order)["timestamp_et"]]
    verdict = soc.IntentClassifier().classify(_ctx("Please note the update."))
    fair = soc.audit_social_fairness(lambda p: 0.5, _fairness_cases(1))
    stamps += [verdict.evaluated_at_et, fair.evaluated_at_et, soc.to_spine_payload(verdict)["timestamp_et"],
               soc.adapt_explanation_for_audience("Hi.", _audience()).evaluated_at_et]
    assert len(stamps) >= 17
    for s in stamps:
        assert _ET_RE.match(s), s
        assert "UTC" not in s and not s.endswith("Z")
