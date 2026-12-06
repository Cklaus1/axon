"""Deterministic tests for the Robotics, Energy and Logistics deep vertical domain labs.

Strictly in-memory / ``tmp_path``: never requires ``/mnt/nas`` to be mounted.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:  # plain `pytest` does not put the repo root on sys.path
    sys.path.insert(0, str(REPO_ROOT))

from tools.cere_intelligence.domains import energy_lab as en  # noqa: E402
from tools.cere_intelligence.domains import logistics_lab as lg  # noqa: E402
from tools.cere_intelligence.domains import robotics_lab as rb  # noqa: E402


def _euclid(pts):
    p = np.array(pts, dtype=float)
    return np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))


def _auth(mod, scope, hours=1.0):
    exp = (datetime.now(rb.ET) + timedelta(hours=hours)).isoformat()
    return mod.GovernanceAuthorization.build("ops-lead", "CHG-1", scope, exp)


# ============================================================ robotics: kinematics
def test_fk_2link_closed_form():
    r = rb.fk_2link(1.0, 1.0, math.pi / 2, -math.pi / 2)
    assert (r.x, r.y) == pytest.approx((1.0, 1.0), abs=1e-12)
    assert r.phi == pytest.approx(0.0, abs=1e-12)
    assert r.joint_positions[0] == (0.0, 0.0) and len(r.joint_positions) == 3
    assert r.link_lengths == (1.0, 1.0) and r.joint_angles == (math.pi / 2, -math.pi / 2)


def test_fk_3link_closed_form():
    r = rb.fk_3link(1.0, 1.0, 0.5, 0.0, math.pi / 2, math.pi / 2)
    assert (r.x, r.y) == pytest.approx((0.5, 1.0), abs=1e-12)
    assert r.phi == pytest.approx(math.pi, abs=1e-12)
    assert len(r.joint_positions) == 4


@pytest.mark.parametrize("bad", [(0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0), (True, 1.0), (float("inf"), 1.0)])
def test_fk_rejects_bad_link_lengths(bad):
    with pytest.raises(rb.RoboticsInputError):
        rb.fk_2link(bad[0], bad[1], 0.1, 0.1)


@pytest.mark.parametrize("q", [float("nan"), float("inf"), True])
def test_fk_rejects_non_finite_angles(q):
    with pytest.raises(rb.RoboticsInputError):
        rb.fk_2link(1.0, 1.0, q, 0.0)


@pytest.mark.parametrize("elbow", ["up", "down"])
@pytest.mark.parametrize("target", [(1.2, 0.7), (-0.4, 1.1), (0.3, -1.5), (1.0, 0.0), (-1.3, -0.2)])
def test_ik_2link_analytical_roundtrip(elbow, target):
    res = rb.ik_2link_analytical(*target, 1.0, 0.8, elbow=elbow)
    assert res.reachable and res.converged
    fk = rb.fk_2link(1.0, 0.8, *res.joint_angles)
    assert math.hypot(fk.x - target[0], fk.y - target[1]) < 1e-9
    assert (res.joint_angles[1] <= 0) == (elbow == "up")


def test_ik_2link_elbow_solutions_differ_and_boundary_reachable():
    up = rb.ik_2link_analytical(1.0, 1.0, 1.0, 1.0, "up").joint_angles
    dn = rb.ik_2link_analytical(1.0, 1.0, 1.0, 1.0, "down").joint_angles
    assert up != dn
    edge = rb.ik_2link_analytical(2.0, 0.0, 1.0, 1.0)  # fully stretched
    assert edge.converged and edge.joint_angles[1] == pytest.approx(0.0, abs=1e-6)


def test_ik_2link_unreachable_fail_closed():
    far = rb.ik_2link_analytical(3.0, 0.0, 1.0, 1.0)
    assert far.reachable is False and far.converged is False and far.joint_angles == ()
    inner = rb.ik_2link_analytical(0.1, 0.0, 1.0, 0.5)  # inside the hole of the annulus
    assert not inner.reachable
    with pytest.raises(rb.WorkspaceReachabilityError):
        rb.ik_2link_analytical(3.0, 0.0, 1.0, 1.0, fail_closed=True)


def test_ik_2link_joint_limits_fail_closed():
    ok = rb.ik_2link_analytical(1.2, 0.7, 1.0, 1.0, "down", joint_limits=[(-3.2, 3.2), (0.0, 3.0)])
    assert ok.converged
    bad = rb.ik_2link_analytical(1.2, 0.7, 1.0, 1.0, "down", joint_limits=[(-3.2, 3.2), (-3.0, -0.1)])
    assert not bad.reachable and not bad.converged
    with pytest.raises(rb.WorkspaceReachabilityError):
        rb.ik_2link_analytical(1.2, 0.7, 1.0, 1.0, "down", joint_limits=[(-3.2, 3.2), (-3.0, -0.1)], fail_closed=True)


def test_ik_dls_2link_roundtrip():
    fk = rb.fk_2link(1.0, 0.8, 0.6, 0.9)
    res = rb.ik_dls_numerical((1.0, 0.8), (fk.x, fk.y))
    assert res.converged and res.reachable
    chk = rb.fk_2link(1.0, 0.8, *res.joint_angles)
    assert math.hypot(chk.x - fk.x, chk.y - fk.y) < 1e-6 and res.position_error <= 1e-9


def test_ik_dls_3link_position_and_pose_roundtrip():
    ls = (1.0, 0.8, 0.5)
    fk = rb.fk_3link(*ls, 0.4, -0.7, 0.9)
    pos = rb.ik_dls_numerical(ls, (fk.x, fk.y))
    assert pos.converged
    pose = rb.ik_dls_numerical(ls, (fk.x, fk.y), target_phi=fk.phi)
    assert pose.converged and pose.orientation_error <= 1e-9
    chk = rb.fk_3link(*ls, *pose.joint_angles)
    assert math.hypot(chk.x - fk.x, chk.y - fk.y) < 1e-6
    assert abs(math.atan2(math.sin(chk.phi - fk.phi), math.cos(chk.phi - fk.phi))) < 1e-6


def test_ik_dls_respects_joint_limits_and_fails_closed():
    ls = (1.0, 1.0)
    fk = rb.fk_2link(*ls, 0.5, 1.0)
    ok = rb.ik_dls_numerical(ls, (fk.x, fk.y), joint_limits=[(-0.1, 1.0), (0.0, 2.0)])
    assert ok.converged and all(lo - 1e-9 <= q <= hi + 1e-9 for q, (lo, hi) in zip(ok.joint_angles, [(-0.1, 1.0), (0.0, 2.0)]))
    # same point is only reachable with q2 > 0 here; forbid it -> fail closed (no angles returned)
    bad = rb.ik_dls_numerical(ls, (fk.x, fk.y), joint_limits=[(-0.1, 1.0), (-2.0, -0.2)])
    assert not bad.converged and bad.joint_angles == ()
    far = rb.ik_dls_numerical(ls, (5.0, 0.0))
    assert not far.reachable and not far.converged
    with pytest.raises(rb.WorkspaceReachabilityError):
        rb.ik_dls_numerical(ls, (5.0, 0.0), fail_closed=True)


# ======================================================================= A*
OPEN = np.zeros((5, 5), dtype=int)
WALLED = np.array([
    [0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 1, 0],
    [1, 1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0, 0],
])


def test_astar_4conn_optimal_and_verified():
    p = rb.astar_plan(WALLED, (0, 0), (4, 5), 4)
    assert p.found and p.cost == 9.0 and p.path[0] == (0, 0) and p.path[-1] == (4, 5)
    v = rb.verify_path_collision_free(WALLED, p.path, (0, 0), (4, 5), 4, expected_length=p.cost, check_optimal=True)
    assert v.valid and v.optimal and v.optimal_cost == 9.0
    assert rb.verify_path_optimal(WALLED, p.path, (0, 0), (4, 5), 4)


def test_astar_8conn_diagonals_shorter_than_4conn():
    p8 = rb.astar_plan(OPEN, (0, 0), (4, 4), 8)
    assert p8.cost == pytest.approx(4 * math.sqrt(2))
    assert p8.cost < rb.astar_plan(OPEN, (0, 0), (4, 4), 4).cost == 8.0


def test_astar_8conn_no_corner_cutting():
    g = np.array([[0, 1], [1, 0]])
    assert not rb.astar_plan(g, (0, 0), (1, 1), 8).found  # diagonal squeeze between two obstacles
    g2 = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    p = rb.astar_plan(g2, (0, 0), (2, 2), 8)
    assert p.found
    v = rb.verify_path_collision_free(g2, p.path, (0, 0), (2, 2), 8, expected_length=p.cost, check_optimal=True)
    assert v.valid and p.cost == pytest.approx(2.0 + math.sqrt(2.0))  # one legal diagonal, not (0,0)->(1,1)
    cut = rb.verify_path_collision_free(np.array([[0, 1], [0, 0]]), [(0, 0), (1, 1)], (0, 0), (1, 1), 8)
    assert not cut.valid and any("corner" in r for r in cut.reasons)


def test_astar_matches_dijkstra_on_random_maps():
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(25):
        g = (rng.random((9, 9)) < 0.25).astype(int)
        g[0, 0] = g[8, 8] = 0
        for conn in (4, 8):
            p = rb.astar_plan(g, (0, 0), (8, 8), conn)
            d = rb.dijkstra_cost(g, (0, 0), (8, 8), conn)
            if math.isinf(d):
                assert not p.found
            else:
                assert p.found and p.cost == pytest.approx(d, abs=1e-9)
                assert rb.verify_path_collision_free(g, p.path, (0, 0), (8, 8), conn, check_optimal=True).valid
                checked += 1
    assert checked > 10


def test_astar_deterministic():
    a = rb.astar_plan(OPEN, (0, 0), (4, 4), 8)
    b = rb.astar_plan(OPEN, (0, 0), (4, 4), 8)
    assert a.path == b.path and a.expanded == b.expanded


def test_astar_fail_closed_blocked_oob_unreachable():
    g = WALLED.copy()
    assert not rb.astar_plan(g, (1, 1), (4, 5)).found  # start on obstacle
    assert not rb.astar_plan(g, (0, 0), (9, 9)).found  # goal OOB
    wall = np.zeros((3, 3), dtype=int)
    wall[:, 1] = 1
    r = rb.astar_plan(wall, (0, 0), (0, 2), 8)
    assert not r.found and r.path == () and "unreachable" in r.reason
    with pytest.raises(rb.RoboticsInputError):
        rb.astar_plan(np.array([[0, 2]]), (0, 0), (0, 1))
    with pytest.raises(rb.RoboticsInputError):
        rb.astar_plan(OPEN, (0, 0), (1, 1), 6)


def test_path_verifier_rejects_each_defect():
    p = list(rb.astar_plan(WALLED, (0, 0), (4, 5), 4).path)
    assert not rb.verify_path_collision_free(WALLED, p[:-1], (0, 0), (4, 5)).valid  # wrong end
    assert not rb.verify_path_collision_free(WALLED, [(0, 0), (1, 1), (4, 5)], (0, 0), (4, 5)).valid  # obstacle
    assert not rb.verify_path_collision_free(WALLED, [(0, 0), (0, 2), (4, 5)], (0, 0), (4, 5)).valid  # jump
    assert not rb.verify_path_collision_free(WALLED, [(0, 0), (-1, 0), (4, 5)], (0, 0), (4, 5)).valid  # OOB
    assert not rb.verify_path_collision_free(WALLED, p, (0, 0), (4, 5), expected_length=3.0).valid  # length
    detour = [(0, 0), (0, 1), (0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (3, 3), (4, 3), (4, 4), (4, 5)]
    v = rb.verify_path_collision_free(WALLED, detour, (0, 0), (4, 5), check_optimal=True)
    assert not v.valid and any("not optimal" in r for r in v.reasons)
    assert not rb.verify_path_collision_free(WALLED, [], (0, 0), (4, 5)).valid


# ================================================================== Kalman
def test_kalman_scalar_matches_closed_form():
    kf = rb.DiscreteKalmanFilter([[1.0]], [[1.0]], [[0.0]], [[1.0]], [0.0], [[1.0]])
    kf.predict()
    x, P = kf.update([2.0])
    assert x[0] == pytest.approx(1.0) and P[0, 0] == pytest.approx(0.5)


def test_kalman_joseph_psd_symmetry_and_accuracy():
    dt = 0.1
    kf = rb.DiscreteKalmanFilter([[1, dt], [0, 1]], [[1, 0]], 1e-4 * np.eye(2), [[0.04]], [0, 0], 10 * np.eye(2))
    rng = np.random.default_rng(7)
    pos, vel = 0.0, 1.0
    for _ in range(300):
        pos += vel * dt
        kf.predict()
        kf.update([pos + rng.normal(0, 0.2)])
        assert np.max(np.abs(kf.P - kf.P.T)) == 0.0
        assert kf.is_covariance_psd()
    assert kf.covariance_min_eigenvalue() > 0
    assert abs(kf.x[1] - vel) < 0.1 and abs(kf.x[0] - pos) < 0.3


def test_kalman_control_input_and_validation():
    kf = rb.DiscreteKalmanFilter([[1.0]], [[1.0]], [[0.1]], [[1.0]], [0.0], [[1.0]], B=[[2.0]])
    x, _ = kf.predict(u=[1.5])
    assert x[0] == pytest.approx(3.0)
    with pytest.raises(rb.RoboticsInputError):
        rb.DiscreteKalmanFilter([[1.0]], [[1.0]], [[0.1]], [[0.0]], [0.0], [[1.0]])  # R not PD
    with pytest.raises(rb.RoboticsInputError):
        rb.DiscreteKalmanFilter([[1.0]], [[1.0]], [[0.1]], [[1.0]], [float("nan")], [[1.0]])
    with pytest.raises(rb.RoboticsInputError):
        kf2 = rb.DiscreteKalmanFilter([[1.0]], [[1.0]], [[0.1]], [[1.0]], [0.0], [[1.0]])
        kf2.predict(u=[1.0])  # no B
    with pytest.raises(rb.RoboticsInputError):
        kf.update([float("inf")])


# ===================================================================== LQR
A_UNSTABLE = np.array([[1.0, 0.05], [0.4905, 1.0]])
B_UNSTABLE = np.array([[0.0], [0.05]])


def test_lqr_scalar_analytic_dare():
    r = rb.solve_discrete_lqr([[2.0]], [[1.0]], [[1.0]], [[1.0]])
    assert r.P[0, 0] == pytest.approx(2.0 + math.sqrt(5.0), rel=1e-9)  # p^2 = 1 + 4p


def test_lqr_stabilizes_unstable_plant():
    assert np.max(np.abs(np.linalg.eigvals(A_UNSTABLE))) > 1.0
    r = rb.solve_discrete_lqr(A_UNSTABLE, B_UNSTABLE, np.eye(2), [[1.0]])
    assert r.converged and r.is_stable and r.spectral_radius < 1.0
    assert r.dare_residual < 1e-9
    assert np.allclose(r.closed_loop_matrix, A_UNSTABLE - B_UNSTABLE @ r.K)
    assert np.max(np.abs(np.linalg.eigvals(r.closed_loop_matrix))) == pytest.approx(r.spectral_radius)
    assert np.allclose(r.P, r.P.T) and np.min(np.linalg.eigvalsh(r.P)) > 0
    x = np.array([1.0, 0.0])
    for _ in range(400):
        x = r.closed_loop_matrix @ x
    assert np.linalg.norm(x) < 1e-6


def test_lqr_invalid_weights_fail_closed():
    with pytest.raises(rb.RoboticsInputError):
        rb.solve_discrete_lqr(A_UNSTABLE, B_UNSTABLE, [[1, 0], [0, -1]], [[1.0]])  # Q not PSD
    with pytest.raises(rb.RoboticsInputError):
        rb.solve_discrete_lqr(A_UNSTABLE, B_UNSTABLE, [[1, 1], [0, 1]], [[1.0]])  # Q not symmetric
    with pytest.raises(rb.RoboticsInputError):
        rb.solve_discrete_lqr(A_UNSTABLE, B_UNSTABLE, np.eye(2), [[0.0]])  # R not PD
    with pytest.raises(rb.RoboticsInputError):
        rb.solve_discrete_lqr(A_UNSTABLE, B_UNSTABLE, np.eye(2), [[float("nan")]])


def test_lqr_unstabilizable_fails_closed():
    A = np.diag([2.0, 0.5])
    B = np.array([[0.0], [1.0]])  # unstable mode uncontrollable
    with pytest.raises(rb.LQRError):
        rb.solve_discrete_lqr(A, B, np.eye(2), [[1.0]])
    soft = rb.solve_discrete_lqr(A, B, np.eye(2), [[1.0]], fail_closed=False)
    assert not soft.converged and not soft.is_stable


# ===================================================================== PID
def test_pid_step_response_converges():
    r = rb.simulate_pid_step(20.0, 2.0, 8.0, dt=0.002, t_final=12.0)
    assert abs(r.steady_state_error) < 1e-3 and r.settled and r.settling_time < 3.0
    assert r.final_value == pytest.approx(1.0, abs=1e-3)
    assert r.rise_time is not None and 0.1 < r.rise_time < 2.0


def test_pid_overshoot_with_low_damping_and_antiwindup():
    under = rb.simulate_pid_step(20.0, 10.0, 8.0, dt=0.002, t_final=12.0)
    assert under.overshoot_pct > 5.0
    damped = rb.simulate_pid_step(20.0, 2.0, 8.0, dt=0.002, t_final=12.0)
    assert damped.overshoot_pct < under.overshoot_pct
    sat = rb.simulate_pid_step(20.0, 2.0, 8.0, dt=0.002, t_final=12.0, u_max=15.0, integral_limit=5.0)
    assert np.max(sat.control) <= 15.0 + 1e-12 and abs(sat.steady_state_error) < 5e-3
    err_d = rb.simulate_pid_step(20.0, 2.0, 8.0, dt=0.002, t_final=12.0, derivative_on="error")
    assert err_d.settled


def test_pid_rejects_invalid():
    with pytest.raises(rb.RoboticsInputError):
        rb.simulate_pid_step(float("nan"), 0, 0)
    with pytest.raises(rb.RoboticsInputError):
        rb.simulate_pid_step(1, 0, 0, m=-1.0)
    with pytest.raises(rb.RoboticsInputError):
        rb.simulate_pid_step(1, 0, 0, setpoint=0.0)
    with pytest.raises(rb.RoboticsInputError):
        rb.simulate_pid_step(1, 0, 0, u_min=1.0, u_max=-1.0)
    with pytest.raises(rb.RoboticsInputError):
        rb.simulate_pid_step(True, 0, 0)


# ============================================================ energy: DC power flow
def _tri(limit=100.0):
    buses = [en.BusSpec(1, 150.0, 0.0, True), en.BusSpec(2, 0.0, 60.0), en.BusSpec(3, 0.0, 90.0)]
    lines = [en.LineSpec("L12", 1, 2, 0.1, limit), en.LineSpec("L13", 1, 3, 0.1, limit),
             en.LineSpec("L23", 2, 3, 0.1, limit)]
    return buses, lines


def test_dc_power_flow_meshed_loop_and_kirchhoff():
    r = en.solve_dc_power_flow(*_tri())
    assert r.flows_mw["L12"] == pytest.approx(70.0, abs=1e-9)
    assert r.flows_mw["L13"] == pytest.approx(80.0, abs=1e-9)
    assert r.flows_mw["L23"] == pytest.approx(10.0, abs=1e-9)
    assert r.max_mismatch_mw < 1e-9 and all(abs(v) < 1e-9 for v in r.bus_mismatch_mw.values())
    assert r.slack_generation_mw == pytest.approx(150.0) and r.theta_rad[1] == 0.0
    assert r.is_secure and not r.violations


def test_dc_power_flow_parallel_lines_current_divider():
    buses = [en.BusSpec("a", 100.0, 0.0, True), en.BusSpec("b", 0.0, 100.0)]
    lines = [en.LineSpec("x", "a", "b", 0.1, 200.0), en.LineSpec("y", "a", "b", 0.3, 200.0)]
    r = en.solve_dc_power_flow(buses, lines)
    assert r.flows_mw["x"] == pytest.approx(75.0) and r.flows_mw["y"] == pytest.approx(25.0)


def test_dc_power_flow_slack_balances_and_pu_base():
    buses = [en.BusSpec(1, 0.0, 0.0, True), en.BusSpec(2, 200.0, 50.0)]
    lines = [en.LineSpec("L", 1, 2, 0.05, 500.0)]
    r = en.solve_dc_power_flow(buses, lines, s_base_mva=50.0)
    assert r.flows_mw["L"] == pytest.approx(-150.0)  # flows from bus 2 to slack
    assert r.slack_generation_mw == pytest.approx(-150.0)  # slack absorbs the 150 MW net surplus
    assert r.theta_rad[2] == pytest.approx(150.0 / 50.0 * 0.05)
    assert r.max_mismatch_mw < 1e-9


def test_dc_power_flow_thermal_violation_and_loading():
    r = en.solve_dc_power_flow(*_tri(limit=75.0))
    assert [v.line_id for v in r.violations] == ["L13"]
    assert r.violations[0].loading_pct == pytest.approx(80.0 / 75.0 * 100.0)
    assert not r.is_secure
    assert not en.solve_dc_power_flow(*_tri(limit=80.0)).violations  # at the limit: not a violation


def test_dc_power_flow_validation_and_islanding_fail_closed():
    b, l = _tri()
    with pytest.raises(en.PowerFlowError):  # no slack
        en.solve_dc_power_flow([en.BusSpec(x.bus_id, x.p_gen_mw, x.p_load_mw) for x in b], l)
    with pytest.raises(en.PowerFlowError):  # two slacks
        en.solve_dc_power_flow([en.BusSpec(1, 0, 0, True), en.BusSpec(2, 0, 0, True)], [])
    with pytest.raises(en.EnergyInputError):
        en.solve_dc_power_flow(b, [en.LineSpec("L", 1, 2, -0.1, 10.0)])
    with pytest.raises(en.EnergyInputError):
        en.solve_dc_power_flow(b, [en.LineSpec("L", 1, 2, 0.1, 0.0)])
    with pytest.raises(en.EnergyInputError):
        en.solve_dc_power_flow(b, [en.LineSpec("L", 1, 2, float("nan"), 10.0)])
    with pytest.raises(en.EnergyInputError):
        en.solve_dc_power_flow([en.BusSpec(1, True, 0.0, True)], [])
    with pytest.raises(en.IslandingError):
        en.solve_dc_power_flow(b, [en.LineSpec("L12", 1, 2, 0.1, 100.0), en.LineSpec("L13", 1, 3, 0.1, 100.0, False)])
    assert issubclass(en.IslandingError, en.PowerFlowError)


def test_n_minus_1_secure_and_insecure():
    ok = en.run_n_minus_1_contingency(*_tri(limit=200.0))
    assert ok.is_n1_secure and ok.insecure_lines == () and len(ok.contingencies) == 3
    assert ok.worst_loading_pct == pytest.approx(75.0)
    bad = en.run_n_minus_1_contingency(*_tri(limit=100.0))
    assert not bad.is_n1_secure and bad.base.is_secure
    assert set(bad.overload_lines) == {"L12", "L13"} and bad.islanding_lines == ()
    c = {x.line_id: x for x in bad.contingencies}
    assert c["L23"].secure and not c["L12"].secure


def test_n_minus_1_islanding_flagged_not_crashed():
    buses = [en.BusSpec(1, 50.0, 0.0, True), en.BusSpec(2, 0.0, 50.0)]
    rep = en.run_n_minus_1_contingency(buses, [en.LineSpec("L", 1, 2, 0.1, 100.0)])
    assert rep.islanding_lines == ("L",) and not rep.is_n1_secure
    assert rep.contingencies[0].islanded and not rep.contingencies[0].solved


# ====================================================================== BESS
SPEC = en.BESSSpec(0.0, 10.0, 0.0, 5.0, 5.0, 0.9, 0.9)


def test_bess_optimizer_known_optimum_and_bounds():
    r = en.optimize_bess_dispatch(SPEC, [10.0, 10.0, 50.0, 50.0])
    assert r.revenue == pytest.approx(9.0 * 0.9 * 50.0 - 10.0 * 10.0, abs=1e-6)  # 305
    assert r.profit == r.revenue > 0 and r.globally_optimal
    assert r.revenue == pytest.approx(r.lp_revenue_bound, abs=1e-6)
    assert all(SPEC.soc_min_mwh - 1e-9 <= s <= SPEC.soc_max_mwh + 1e-9 for s in r.soc_mwh)
    assert max(r.p_charge_mw) <= 5.0 + 1e-12 and max(r.p_discharge_mw) <= 5.0 + 1e-12
    assert all(min(c, d) == 0.0 for c, d in zip(r.p_charge_mw, r.p_discharge_mw))


def test_bess_optimizer_beats_bruteforce_grid():
    spec = en.BESSSpec(1.0, 4.0, 2.0, 2.0, 2.0, 0.9, 0.8)
    prices = [20.0, 60.0, 15.0, 70.0]
    best = en.optimize_bess_dispatch(spec, prices)
    levels = [-2.0, -1.0, 0.0, 1.0, 2.0]  # net grid power (neg = charge)
    import itertools
    bf = 0.0
    for combo in itertools.product(levels, repeat=4):
        pc = [max(-x, 0.0) for x in combo]
        pd = [max(x, 0.0) for x in combo]
        try:
            bf = max(bf, en.simulate_bess_schedule(spec, pc, pd, prices_per_mwh=prices).revenue)
        except en.BESSInfeasibleError:
            continue
    assert best.revenue >= bf - 1e-9 and best.revenue > 0


def test_bess_no_profit_when_spread_below_loss_threshold():
    spec = en.BESSSpec(0.0, 10.0, 0.0, 5.0, 5.0, 0.9, 0.9)
    flat = en.optimize_bess_dispatch(spec, [50.0, 52.0, 50.0, 52.0])  # spread ratio 1.04 < 1/0.81
    assert flat.profit == pytest.approx(0.0, abs=1e-9)
    const = en.optimize_bess_dispatch(spec, [30.0] * 6)
    assert const.profit == pytest.approx(0.0, abs=1e-9)
    just = en.optimize_bess_dispatch(spec, [10.0, 10.0 / 0.81 * 1.05])
    assert just.profit > 0


def test_bess_asymmetric_efficiency_energy_conservation():
    spec = en.BESSSpec(0.5, 9.0, 3.0, 4.0, 3.0, 0.92, 0.85)
    pc = [4.0, 0.0, 0.0, 2.0, 0.0]
    pd = [0.0, 0.0, 3.0, 0.0, 1.0]
    s = en.simulate_bess_schedule(spec, pc, pd, dt_hours=0.5, prices_per_mwh=[10, 20, 30, 40, 50])
    exp = 3.0 + 0.5 * (0.92 * 4.0) - 0.5 * 3.0 / 0.85 + 0.5 * 0.92 * 2.0 - 0.5 * 1.0 / 0.85
    assert s.soc_mwh[-1] == pytest.approx(exp, abs=1e-12)
    assert s.conservation_residual_internal < 1e-9 and s.conservation_residual_grid < 1e-9
    assert abs((s.soc_mwh[-1] - s.soc_mwh[0]) - (s.e_charged_internal_mwh - s.e_discharged_internal_mwh)) < 1e-9
    assert abs((s.e_grid_in_mwh - s.e_grid_out_mwh - s.e_losses_mwh) - s.soc_delta_mwh) < 1e-9
    assert s.e_losses_mwh > 0


def test_bess_simulation_fail_closed_on_violations():
    for pc, pd in (([6.0], [0.0]), ([0.0], [6.0]), ([1.0], [1.0]), ([0.0], [1.0]), ([-1.0], [0.0])):
        with pytest.raises(en.BESSInfeasibleError):
            en.simulate_bess_schedule(SPEC, pc, pd)
    with pytest.raises(en.BESSInfeasibleError):  # overfill
        en.simulate_bess_schedule(SPEC, [5.0, 5.0, 5.0], [0.0, 0.0, 0.0])
    with pytest.raises(en.EnergyInputError):
        en.BESSSpec(0.0, 10.0, 0.0, 5.0, 5.0, 1.2, 0.9).validate()
    with pytest.raises(en.EnergyInputError):
        en.optimize_bess_dispatch(SPEC, [10.0, float("nan")])
    with pytest.raises(en.BESSInfeasibleError):
        en.BESSSpec(0.0, 10.0, 11.0, 5.0, 5.0).validate()


# ======================================================== LCOE / CF / RoCoF
def test_lcoe_zero_and_positive_discount():
    z = en.compute_lcoe(1000.0, 10.0, 10, 0.0, fixed_om_per_year=50.0, variable_om_per_mwh=2.0, fuel_cost_per_mwh=3.0)
    assert z == pytest.approx((1000.0 + 10 * 50.0 + 10 * 10.0 * 5.0) / 100.0)
    r, n = 0.07, 25
    ann = (1 - (1 + r) ** -n) / r
    p = en.compute_lcoe(3_000_000.0, 8000.0, n, r, fixed_om_per_year=40_000.0)
    assert p == pytest.approx((3_000_000.0 + 40_000.0 * ann) / (8000.0 * ann), rel=1e-12)
    assert p > z / 100 and en.compute_lcoe(1000.0, 10.0, 10, 0.05) > en.compute_lcoe(1000.0, 10.0, 10, 0.0)


def test_lcoe_degradation_and_validation():
    base = en.compute_lcoe(1000.0, 10.0, 10, 0.05)
    deg = en.compute_lcoe(1000.0, 10.0, 10, 0.05, degradation_rate=0.01)
    assert deg > base
    q = 0.99 / 1.05
    pv_e = 10.0 / 1.05 * (1 - q ** 10) / (1 - q)
    assert deg == pytest.approx(1000.0 / pv_e, rel=1e-12)
    for kw in ({"capex": -1.0}, {"discount_rate": -0.01}, {"discount_rate": float("nan")},
               {"lifetime_years": 0}, {"lifetime_years": True}, {"annual_energy_mwh": 0.0}, {"degradation_rate": 1.0}):
        args = dict(capex=1.0, annual_energy_mwh=1.0, lifetime_years=5, discount_rate=0.05)
        args.update(kw)
        with pytest.raises(en.EnergyInputError):
            en.compute_lcoe(**args)


def test_capacity_factor_series_and_totals():
    assert en.compute_capacity_factor(100.0, [50.0, 100.0, 0.0, 50.0]) == pytest.approx(0.5)
    assert en.compute_capacity_factor(100.0, [50.0, 100.0], interval_hours=0.5) == pytest.approx(0.75)
    assert en.compute_capacity_factor(50.0, total_energy_mwh=8760.0 * 50.0 * 0.35, total_hours=8760.0) == pytest.approx(0.35)
    with pytest.raises(en.EnergyInputError):
        en.compute_capacity_factor(100.0, [101.0])
    with pytest.raises(en.EnergyInputError):
        en.compute_capacity_factor(100.0, total_energy_mwh=1e9, total_hours=10.0)
    with pytest.raises(en.EnergyInputError):
        en.compute_capacity_factor(100.0)
    with pytest.raises(en.EnergyInputError):
        en.compute_capacity_factor(100.0, [1.0], total_energy_mwh=1.0, total_hours=1.0)


def test_rocof_swing_equation_inertia_and_limit():
    r = en.compute_rocof(500.0, 4.0, 10000.0, 50.0, rocof_limit_hz_s=1.0)
    assert r.rocof_hz_s == pytest.approx(500.0 * 50.0 / (2 * 4.0 * 10000.0), abs=1e-15)
    assert r.stable and r.h_min_sec == pytest.approx(500.0 * 50.0 / (2 * 10000.0 * 1.0))
    bad = en.compute_rocof(2000.0, 2.0, 10000.0, 50.0, rocof_limit_hz_s=0.5)
    assert not bad.stable and bad.h_margin_sec < 0 and bad.rocof_hz_s == pytest.approx(2.5)
    assert en.compute_rocof(-500.0, 4.0, 10000.0).rocof_hz_s < 0
    gens = [en.GeneratorInertia(5.0, 500.0), en.GeneratorInertia(3.0, 1000.0), en.GeneratorInertia(9.0, 9999.0, online=False)]
    assert en.aggregate_system_inertia(gens, 1000.0) == pytest.approx((2500.0 + 3000.0) / 1000.0)
    with pytest.raises(en.EnergyInputError):
        en.compute_rocof(1.0, 0.0, 100.0)
    with pytest.raises(en.EnergyInputError):
        en.compute_rocof(float("inf"), 1.0, 100.0)


# ====================================================== logistics: TSP / CVRP
def test_tsp_two_opt_strictly_improves_crossing_tour_and_is_local_optimum():
    D = _euclid([(0, 0), (2, 2), (2, 0), (0, 2), (1, 1)])
    r = lg.solve_tsp(D)
    assert r.optimized_length < r.initial_length and r.improvement_pct > 0 and r.two_opt_swaps >= 1
    assert r.is_2opt_optimal and lg.is_2opt_optimal(r.tour, D)
    assert r.tour[0] == r.tour[-1] == 0 and sorted(r.tour[:-1]) == [0, 1, 2, 3, 4]
    assert lg.tour_length(r.tour, D) == pytest.approx(r.optimized_length)
    assert not lg.is_2opt_optimal(r.initial_tour, D)


def test_tsp_random_instances_valid_and_deterministic():
    rng = np.random.default_rng(5)
    for n in (4, 8, 15):
        D = _euclid(rng.random((n, 2)) * 100)
        a, b = lg.solve_tsp(D, start_node=1), lg.solve_tsp(D, start_node=1)
        assert a == b and a.is_2opt_optimal and a.optimized_length <= a.initial_length + 1e-9
        assert a.tour[0] == a.tour[-1] == 1 and sorted(a.tour[:-1]) == list(range(n))


def test_tsp_validation():
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_tsp([[0, 1], [1, 1]])  # non-zero diagonal
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_tsp([[0, -1], [-1, 0]])
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_tsp([[0, float("nan")], [1, 0]])
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_tsp([[0, 1], [1, 0]], start_node=5)


CVRP_PTS = [(0, 0), (0, 4), (1, 5), (4, 0), (5, 1), (-4, 0), (-5, -1), (0, -4)]
CVRP_DEM = [0, 4, 4, 4, 4, 4, 4, 4]


def test_cvrp_solver_feasible_and_verified():
    D = _euclid(CVRP_PTS)
    r = lg.solve_cvrp(D, CVRP_DEM, 12)
    assert r.feasible and r.verification.valid and len(r.routes) == 3
    assert all(route[0] == 0 == route[-1] for route in r.routes) and max(r.route_loads) <= 12
    visited = sorted(c for route in r.routes for c in route[1:-1])
    assert visited == list(range(1, 8))
    again = lg.verify_cvrp_solution(r.routes, CVRP_DEM, 12, D)
    assert again.valid and again.total_distance == pytest.approx(r.total_distance)
    naive = sum(2 * D[0, i] for i in range(1, 8))
    assert r.total_distance < naive


def test_cvrp_verifier_rejects_capacity_missing_duplicate_and_depot():
    D = _euclid(CVRP_PTS)
    over = lg.verify_cvrp_solution([(0, 1, 2, 3, 4, 0), (0, 5, 6, 7, 0)], CVRP_DEM, 12, D)
    assert not over.valid and any("capacity" in v for v in over.violations)
    miss = lg.verify_cvrp_solution([(0, 1, 2, 0)], CVRP_DEM, 12, D)
    assert not miss.valid and any("customer 7 is not visited" in v for v in miss.violations)
    dup = lg.verify_cvrp_solution([(0, 1, 2, 3, 0), (0, 3, 4, 5, 0), (0, 6, 7, 0)], CVRP_DEM, 12, D)
    assert not dup.valid and any("visited 2 times" in v for v in dup.violations)
    nodepot = lg.verify_cvrp_solution([(1, 2, 3, 0), (0, 4, 5, 6, 0), (0, 7, 0)], CVRP_DEM, 12, D)
    assert not nodepot.valid and any("depot" in v for v in nodepot.violations)
    ok = lg.verify_cvrp_solution([(0, 1, 2, 3, 0), (0, 4, 5, 6, 0), (0, 7, 0)], CVRP_DEM, 12, D)
    assert ok.valid and ok.total_distance == pytest.approx(sum(ok.route_distances))


def test_cvrp_fails_closed_when_single_demand_exceeds_capacity():
    with pytest.raises(lg.InfeasibleRoutingError):
        lg.solve_cvrp(_euclid(CVRP_PTS), [0, 40, 1, 1, 1, 1, 1, 1], 12)
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_cvrp(_euclid(CVRP_PTS), [0, 1], 12)
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_cvrp(_euclid(CVRP_PTS), CVRP_DEM, float("inf"))


# ============================================================== inventory
def test_eoq_closed_form_and_strict_minimality():
    r = lg.compute_eoq(1200.0, 100.0, 6.0)
    assert r.eoq == pytest.approx(math.sqrt(2 * 1200.0 * 100.0 / 6.0)) == pytest.approx(200.0)
    assert r.annual_cost == pytest.approx(math.sqrt(2 * 1200.0 * 100.0 * 6.0))
    assert r.orders_per_year == pytest.approx(6.0) and r.cycle_time_years == pytest.approx(1 / 6.0)
    assert r.ordering_cost_per_year == pytest.approx(r.holding_cost_per_year)
    for f in (0.5, 0.9, 0.99, 1.01, 1.1, 2.0):
        assert lg.eoq_cost(1200.0, 100.0, 6.0, r.eoq * f) > r.annual_cost
    for bad in ((0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, float("nan")), (True, 1.0, 1.0)):
        with pytest.raises(lg.LogisticsInputError):
            lg.compute_eoq(*bad)


def test_reorder_point_and_safety_stock():
    r = lg.compute_reorder_point(100.0, 20.0, 4, service_level=0.95)
    z = NormalDist().inv_cdf(0.95)
    assert r.z_score == z and r.safety_stock == pytest.approx(z * 20.0 * 2.0)
    assert r.reorder_point == pytest.approx(400.0 + z * 40.0)
    fixed = lg.compute_reorder_point(100.0, 20.0, 4, z_score=1.0)
    assert fixed.safety_stock == pytest.approx(40.0) and fixed.reorder_point == pytest.approx(440.0)
    assert lg.compute_reorder_point(100.0, 0.0, 9).safety_stock == 0.0
    assert lg.compute_reorder_point(10.0, 2.0, 1, 0.5).safety_stock == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(lg.LogisticsInputError):
        lg.compute_reorder_point(10.0, 2.0, 1, service_level=1.0)
    with pytest.raises(lg.LogisticsInputError):
        lg.compute_reorder_point(10.0, -2.0, 1)


def test_sS_simulator_fill_rate_stockout_rate_and_conservation():
    dem = [10.0] * 10
    ok = lg.simulate_s_S_policy(dem, 25.0, 60.0, 1, 40.0)
    assert ok.fill_rate == 1.0 and ok.stockout_rate == 0.0 and ok.conservation_residual < 1e-9
    starved = lg.simulate_s_S_policy([10.0] * 10, 0.0, 10.0, 3, 15.0)
    assert 0 < starved.fill_rate < 1.0 and starved.stockout_rate > 0
    assert starved.total_fulfilled + starved.total_stockout == pytest.approx(starved.total_demand)
    assert starved.fill_rate == pytest.approx(starved.total_fulfilled / starved.total_demand)
    assert starved.conservation_residual < 1e-9 and starved.avg_on_hand >= 0
    zero = lg.simulate_s_S_policy([5.0, 5.0], 0.0, 1.0, 0, 0.0)
    assert zero.conservation_residual < 1e-9


def test_sS_bullwhip_ratio_exceeds_one():
    rng = np.random.default_rng(11)
    dem = [float(x) for x in rng.integers(5, 16, size=300)]
    r = lg.simulate_s_S_policy(dem, 40.0, 90.0, 2, 60.0)
    assert r.order_variance == pytest.approx(float(np.var(r.orders)))
    assert r.demand_variance == pytest.approx(float(np.var(dem)))
    assert r.bullwhip_ratio == pytest.approx(r.order_variance / r.demand_variance) and r.bullwhip_ratio > 1.0
    assert r.fill_rate > 0.95


def test_sS_validation():
    with pytest.raises(lg.LogisticsInputError):
        lg.simulate_s_S_policy([1.0, -1.0], 1.0, 2.0, 1, 0.0)
    with pytest.raises(lg.LogisticsInputError):
        lg.simulate_s_S_policy([1.0], 5.0, 2.0, 1, 0.0)
    with pytest.raises(lg.LogisticsInputError):
        lg.simulate_s_S_policy([1.0], 1.0, 2.0, -1, 0.0)
    with pytest.raises(lg.LogisticsInputError):
        lg.simulate_s_S_policy([1.0], 1.0, 2.0, 1, float("nan"))


# ============================================================ min-cost flow
def test_mcf_known_optimum_conservation_certificate():
    edges = [lg.FlowEdge(0, 1, 2, 1), lg.FlowEdge(0, 2, 2, 2), lg.FlowEdge(1, 2, 1, 0),
             lg.FlowEdge(1, 3, 1, 3), lg.FlowEdge(2, 3, 2, 1)]
    r = lg.solve_min_cost_flow(4, edges, 0, 3, 3)
    assert r.feasible and r.flow_value == 3 and r.total_cost == pytest.approx(9.0)
    assert r.conservation_ok and r.capacity_ok and r.no_negative_cycle and r.optimal_certificate
    assert all(0 <= f <= e.capacity for f, e in zip(r.edge_flows, edges))
    assert sum(f for f, e in zip(r.edge_flows, edges) if e.u == 0) == 3


def test_mcf_requires_reverse_edge_rerouting():
    s, a, b, t = 0, 1, 2, 3
    edges = [lg.FlowEdge(s, a, 1, 1), lg.FlowEdge(s, b, 1, 5), lg.FlowEdge(a, b, 1, 1),
             lg.FlowEdge(a, t, 1, 5), lg.FlowEdge(b, t, 1, 1)]
    one = lg.solve_min_cost_flow(4, edges, s, t, 1)
    assert one.total_cost == pytest.approx(3.0) and one.edge_flows[2] == 1.0  # s-a-b-t
    two = lg.solve_min_cost_flow(4, edges, s, t, 2)
    assert two.feasible and two.total_cost == pytest.approx(12.0)
    assert two.edge_flows[2] == 0.0  # a->b flow cancelled through its residual reverse arc
    assert two.edge_flows == (1.0, 1.0, 0.0, 1.0, 1.0) and two.optimal_certificate


def test_mcf_matches_bruteforce_on_random_unit_networks():
    import itertools
    rng = np.random.default_rng(2)
    for _ in range(6):
        n = 5
        pairs = [(u, v) for u in range(n) for v in range(n) if u != v and rng.random() < 0.5]
        edges = [lg.FlowEdge(u, v, int(rng.integers(1, 3)), int(rng.integers(0, 6))) for u, v in pairs]
        if len(edges) > 9:
            edges = edges[:9]
        best = {}
        for fl in itertools.product(*[range(int(e.capacity) + 1) for e in edges]):
            bal = [0] * n
            for f, e in zip(fl, edges):
                bal[e.u] -= f
                bal[e.v] += f
            if all(bal[i] == 0 for i in (1, 2, 3)) and bal[4] == -bal[0] and bal[4] >= 0:
                c = sum(f * e.unit_cost for f, e in zip(fl, edges))
                best[bal[4]] = min(best.get(bal[4], 10 ** 9), c)
        for val, cost in best.items():
            r = lg.solve_min_cost_flow(n, edges, 0, 4, val)
            if any(e.u == e.v for e in edges):
                continue
            assert r.feasible and r.total_cost == pytest.approx(cost)
        mx = max(best) if best else 0
        r = lg.solve_min_cost_flow(n, edges, 0, 4, mx + 1)
        assert not r.feasible


def test_mcf_infeasible_demand_fails_closed():
    edges = [lg.FlowEdge(0, 1, 2, 1), lg.FlowEdge(1, 2, 1, 1)]
    r = lg.solve_min_cost_flow(3, edges, 0, 2, 2)
    assert not r.feasible and not r.optimal_certificate and r.flow_value == 1 and "max flow" in r.reason
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_min_cost_flow(3, edges, 0, 0, 1)
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_min_cost_flow(3, [lg.FlowEdge(0, 1, -1, 1)], 0, 2, 1)
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_min_cost_flow(3, [lg.FlowEdge(0, 1, 1, float("nan"))], 0, 2, 1)
    with pytest.raises(lg.LogisticsInputError):  # negative cycle
        lg.solve_min_cost_flow(3, [lg.FlowEdge(0, 1, 1, -5), lg.FlowEdge(1, 0, 1, 1), lg.FlowEdge(1, 2, 1, 1)], 0, 2, 1)


# ===================================================================== CPM
def _cpm_tasks():
    return [lg.CPMTask("A", 3), lg.CPMTask("B", 2, ("A",)), lg.CPMTask("C", 4, ("A",)),
            lg.CPMTask("D", 2, ("B", "C")), lg.CPMTask("E", 1, ("A",))]


def test_cpm_forward_backward_float_and_critical_path():
    r = lg.solve_cpm(_cpm_tasks())
    assert r.es == {"A": 0, "B": 3, "C": 3, "D": 7, "E": 3}
    assert r.ef == {"A": 3, "B": 5, "C": 7, "D": 9, "E": 4}
    assert r.lf == {"A": 3, "B": 7, "C": 7, "D": 9, "E": 9}
    assert r.ls == {"A": 3 - 3, "B": 5, "C": 3, "D": 7, "E": 8}
    assert r.total_float == {"A": 0, "B": 2, "C": 0, "D": 0, "E": 5}
    assert r.free_float["B"] == 2 and r.free_float["E"] == 5 and r.free_float["C"] == 0
    assert r.project_duration == 9 and r.critical_tasks == ("A", "C", "D")
    assert r.critical_paths == (("A", "C", "D"),)


def test_cpm_multiple_critical_paths_and_free_float_differs_from_total():
    tasks = [lg.CPMTask("S", 1), lg.CPMTask("X", 2, ("S",)), lg.CPMTask("Y", 2, ("S",)), lg.CPMTask("Z", 1, ("X", "Y")),
             lg.CPMTask("P", 1, ("S",)), lg.CPMTask("Q", 1, ("P",)), lg.CPMTask("R", 4, ("Q",))]
    r = lg.solve_cpm(tasks)
    assert r.project_duration == 7.0 and set(r.critical_paths) == {("S", "P", "Q", "R")} | set()
    # P, Q have float 0 here; X/Y have float: path S-X-Z = 4 vs 7
    assert r.total_float["X"] == 3 and r.free_float["X"] == 0  # X's successor Z starts at 3 == EF(X)
    assert r.free_float["Z"] == 3 and r.total_float["Z"] == 3
    twin = lg.solve_cpm([lg.CPMTask("a", 2), lg.CPMTask("b", 2), lg.CPMTask("c", 1, ("a", "b"))])
    assert set(twin.critical_paths) == {("a", "c"), ("b", "c")} and twin.project_duration == 3


def test_cpm_cycle_unknown_predecessor_and_validation_fail_closed():
    with pytest.raises(lg.CyclicDependencyError):
        lg.solve_cpm([lg.CPMTask("X", 1, ("Y",)), lg.CPMTask("Y", 1, ("Z",)), lg.CPMTask("Z", 1, ("X",))])
    with pytest.raises(lg.CyclicDependencyError):
        lg.solve_cpm([lg.CPMTask("X", 1, ("X",))])
    with pytest.raises(lg.UnknownPredecessorError):
        lg.solve_cpm([lg.CPMTask("X", 1, ("ghost",))])
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_cpm([lg.CPMTask("X", -1)])
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_cpm([lg.CPMTask("X", float("nan"))])
    with pytest.raises(lg.LogisticsInputError):
        lg.solve_cpm([lg.CPMTask("X", 1), lg.CPMTask("X", 2)])


# ============================================================ safety guards
def test_physical_actuation_guard_default_and_governance():
    lab = rb.RoboticsLab()
    assert lab.physical_actuation is False
    with pytest.raises(rb.PhysicalActuationGuardError):
        lab.command_actuator(0, 0.1)
    with pytest.raises(rb.PhysicalActuationGuardError):
        rb.RoboticsLab(physical_actuation=True)
    with pytest.raises(rb.PhysicalActuationGuardError):
        lab.enable_physical_actuation(None)
    wrong = _auth(rb, "grid_actuation")
    with pytest.raises(rb.PhysicalActuationGuardError):
        lab.enable_physical_actuation(wrong)
    expired = _auth(rb, "physical_actuation", hours=-1.0)
    with pytest.raises(rb.PhysicalActuationGuardError):
        lab.enable_physical_actuation(expired)
    forged = rb.GovernanceAuthorization("x", "t", "physical_actuation", (datetime.now(rb.ET) + timedelta(hours=1)).isoformat(), "0" * 64)
    with pytest.raises(rb.PhysicalActuationGuardError):
        lab.enable_physical_actuation(forged)
    assert lab.physical_actuation is False
    sent = []
    gov = rb.RoboticsLab(physical_actuation=True, governance_authorization=_auth(rb, "physical_actuation"),
                         actuator_sink=lambda j, v: sent.append((j, v)))
    rec = gov.command_actuator(1, 0.25)
    assert rec.dispatched and sent == [(1, 0.25)] and gov.audit_log == [rec]
    with pytest.raises(rb.RoboticsInputError):
        gov.command_actuator(0, float("nan"))


def test_grid_actuation_guard_default_and_governance():
    lab = en.EnergyLab()
    assert lab.grid_actuation is False
    for call in (lambda: lab.scada_write("p", 1.0), lambda: lab.operate_breaker("b1", True),
                 lambda: lab.dispatch_setpoint("u1", 10.0), lambda: en.EnergyLab(grid_actuation=True)):
        with pytest.raises(en.GridActuationGuardError):
            call()
    with pytest.raises(en.GridActuationGuardError):
        lab.enable_grid_actuation(_auth(en, "physical_actuation"))
    sent = []
    gov = en.EnergyLab(grid_actuation=True, governance_authorization=_auth(en, "grid_actuation"),
                       scada_sink=lambda a, t, v: sent.append((a, t, v)))
    gov.operate_breaker("b1", False)
    gov.dispatch_setpoint("u1", 12.5)
    assert sent == [("breaker", "b1", False), ("dispatch", "u1", 12.5)] and len(gov.audit_log) == 2
    with pytest.raises(en.EnergyInputError):
        gov.dispatch_setpoint("u1", -1.0)
    # the pure solvers stay usable with the guard closed
    assert lab.solve_dc_power_flow(*_tri()).is_secure


def test_dispatch_actuation_guard_default_and_governance():
    lab = lg.LogisticsLab()
    assert lab.dispatch_actuation is False
    for call in (lambda: lab.dispatch_vehicle("v1", [0, 1, 0]), lambda: lab.place_purchase_order("sku", 5.0),
                 lambda: lg.LogisticsLab(dispatch_actuation=True)):
        with pytest.raises(lg.DispatchActuationGuardError):
            call()
    with pytest.raises(lg.DispatchActuationGuardError):
        lab.enable_dispatch_actuation(_auth(lg, "grid_actuation"))
    sent = []
    gov = lg.LogisticsLab(dispatch_actuation=True, governance_authorization=_auth(lg, "dispatch_actuation"),
                          dispatch_sink=lambda a, t, p: sent.append((a, t, p)))
    gov.dispatch_vehicle("v7", [0, 3, 0])
    assert sent == [("fleet_dispatch", "v7", [0, 3, 0])]
    with pytest.raises(lg.LogisticsInputError):
        gov.place_purchase_order("sku", 0.0)


# ====================================================== suites + export + meta
@pytest.mark.parametrize("fn,name", [(rb.run_robotics_comp_10, "Robotics-Comp-10"),
                                     (en.run_energy_comp_10, "Energy-Comp-10"),
                                     (lg.run_logistics_comp_10, "Logistics-Comp-10")])
def test_comp_10_suites_pass(fn, name):
    rep = fn()
    assert rep.suite_name == name and rep.total_count == 10 and rep.passed_count == 10 and rep.all_passed
    assert all(t.passed for t in rep.tasks), [t for t in rep.tasks if not t.passed]
    assert len({t.name for t in rep.tasks}) == 10
    d = rep.to_dict()
    assert json.loads(json.dumps(d))["passed_count"] == 10


def test_all_three_suites_30_of_30():
    reps = [rb.run_robotics_comp_10(), en.run_energy_comp_10(), lg.run_logistics_comp_10()]
    assert sum(r.passed_count for r in reps) == sum(r.total_count for r in reps) == 30


@pytest.mark.parametrize("mod,dom", [(rb, "robotics"), (en, "energy"), (lg, "logistics")])
def test_horizontal_export_deterministic_signed_and_written(mod, dom, tmp_path):
    a = mod.export_horizontal_knowledge()
    b = mod.export_horizontal_knowledge()
    assert a["sha256"] == b["sha256"] and len(a["sha256"]) == 64 and a["domain_id"] == dom
    import hashlib
    assert hashlib.sha256(mod._canonical_json(a["payload"]).encode()).hexdigest() == a["sha256"]
    assert a["payload"]["verification"]["passed"] == 10 and a["payload"]["safety"]["simulation_only"] is True
    out = tmp_path / "nested" / f"{dom}.json"
    c = mod.export_horizontal_knowledge(output_path=out)
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk["sha256"] == c["sha256"] == a["sha256"] and on_disk["payload"] == json.loads(json.dumps(c["payload"]))
    assert not list(out.parent.glob("*.tmp*"))
    assert json.loads(json.dumps(a)) == a


@pytest.mark.parametrize("mod,dom", [(rb, "robotics"), (en, "energy"), (lg, "logistics")])
def test_ugreen_nas_storage_defaults(mod, dom):
    assert mod.DEFAULT_STORAGE_ROOT == Path(f"/mnt/nas/Models/cere-intelligence-library/domains/{dom}")
    assert mod.DOMAIN_ID == dom
    lab_cls = {"robotics": rb.RoboticsLab, "energy": en.EnergyLab, "logistics": lg.LogisticsLab}[dom]
    assert lab_cls().storage_root == mod.DEFAULT_STORAGE_ROOT
    assert lab_cls(storage_root=Path("/tmp/override-x")).storage_root == Path("/tmp/override-x")
    assert lab_cls().manifest().storage_root == str(mod.DEFAULT_STORAGE_ROOT)


@pytest.mark.parametrize("mod", [rb, en, lg])
def test_timestamps_are_eastern_time_never_utc(mod):
    stamps = [mod._now_et(), mod.export_horizontal_knowledge()["generated_at_et"]]
    run = {rb: rb.run_robotics_comp_10, en: en.run_energy_comp_10, lg: lg.run_logistics_comp_10}[mod]()
    stamps += [run.timestamp_et]
    for s in stamps:
        assert s.endswith(("-05:00", "-04:00")), s
        assert not s.endswith("Z") and "+00:00" not in s
        off = datetime.fromisoformat(s).utcoffset()
        assert off in (timedelta(hours=-5), timedelta(hours=-4))
    assert str(mod.ET) == "America/New_York"


def test_sources_never_use_utcnow_or_utc_suffix():
    d = REPO_ROOT / "tools" / "cere_intelligence" / "domains"
    for name in ("robotics_lab.py", "energy_lab.py", "logistics_lab.py"):
        src = (d / name).read_text(encoding="utf-8")
        assert "utcnow" not in src and "timezone.utc" not in src and "datetime.now(ET).isoformat()" in src


def test_labs_work_without_nas_mounted_and_without_domain_sdk():
    for mod in (rb, en, lg):
        assert isinstance(mod.DOMAIN_SDK_AVAILABLE, bool)
        assert mod.DEFAULT_STORAGE_ROOT.is_absolute()
    m = rb.RoboticsLab().manifest()
    assert m.domain_id == "robotics" and m.safety["physical_actuation"] is False and "fk_2link" in m.capabilities
    assert en.EnergyLab().manifest().safety["grid_actuation"] is False
    assert lg.LogisticsLab().manifest().safety["dispatch_actuation"] is False


_MISSING = object()


def _load_isolated(name: str, blocked_sdk: bool):
    """Import a fresh private copy of a lab module, optionally with domain_sdk made unimportable."""
    import importlib.util

    path = REPO_ROOT / "tools" / "cere_intelligence" / "domains" / f"{name}.py"
    sdk_key = "tools.cere_intelligence.domains.domain_sdk"
    saved = sys.modules.get(sdk_key, _MISSING)
    pkg = sys.modules.get("tools.cere_intelligence.domains")
    saved_attr = getattr(pkg, "domain_sdk", _MISSING) if pkg is not None else _MISSING
    if blocked_sdk:
        sys.modules[sdk_key] = None  # makes `import` raise ImportError
        if saved_attr is not _MISSING:
            delattr(pkg, "domain_sdk")  # `from pkg import sub` would otherwise find the cached attribute
    try:
        mod_name = f"_isolated_{name}_{int(blocked_sdk)}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod  # dataclasses resolve string annotations via sys.modules
        spec.loader.exec_module(mod)
    finally:
        if saved is _MISSING:
            sys.modules.pop(sdk_key, None)
        else:
            sys.modules[sdk_key] = saved
        if blocked_sdk and saved_attr is not _MISSING:
            setattr(pkg, "domain_sdk", saved_attr)
    return mod



@pytest.mark.parametrize("name", ["robotics_lab", "energy_lab", "logistics_lab"])
def test_merge_safe_lazy_domain_sdk_import_with_and_without_sdk(name):
    d = REPO_ROOT / "tools" / "cere_intelligence" / "domains"
    assert (d / f"{name}.py").is_file()
    src = (d / f"{name}.py").read_text(encoding="utf-8")
    # lazy / tolerant: the SDK import sits inside try/except ImportError, never a hard top-level import
    assert "except ImportError" in src and "_domain_sdk = None" in src
    assert "\nfrom tools.cere_intelligence.domains import domain_sdk" not in src
    assert "\nimport tools.cere_intelligence.domains.domain_sdk" not in src

    # domain_sdk mocked as unavailable
    absent = _load_isolated(name, blocked_sdk=True)
    assert absent.DOMAIN_SDK_AVAILABLE is False and absent._domain_sdk is None
    # whatever the real worktree/main state is (SDK present or not), the module still loads and is consistent
    natural = _load_isolated(name, blocked_sdk=False)
    assert natural.DOMAIN_SDK_AVAILABLE is (natural._domain_sdk is not None)
    if (d / "domain_sdk.py").is_file():
        assert natural.DOMAIN_SDK_AVAILABLE is True

    labs = {"robotics_lab": "RoboticsLab", "energy_lab": "EnergyLab", "logistics_lab": "LogisticsLab"}
    for mod in (absent, natural):
        m = getattr(mod, labs[name])().manifest()
        assert m.domain_sdk_available is mod.DOMAIN_SDK_AVAILABLE
        assert mod.ET is not None


@pytest.mark.parametrize("mod", [rb, en, lg], ids=["robotics", "energy", "logistics"])
@pytest.mark.parametrize("make_exp", [
    lambda: (datetime.now(rb.ET) + timedelta(hours=1)).astimezone(timezone.utc).isoformat(),  # +00:00
    lambda: (datetime.now(rb.ET) + timedelta(hours=1)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # Z
    lambda: (datetime.now(rb.ET) + timedelta(hours=1)).astimezone(timezone(timedelta(hours=1))).isoformat(),  # non-ET
], ids=["plus0000", "zulu", "non_et_offset"])
def test_governance_rejects_non_eastern_expiry(mod, make_exp):
    scope = {rb: "physical_actuation", en: "grid_actuation", lg: "dispatch_actuation"}[mod]
    guard = {rb: rb.PhysicalActuationGuardError, en: en.GridActuationGuardError, lg: lg.DispatchActuationGuardError}[mod]
    bad = mod.GovernanceAuthorization.build("ops-lead", "CHG-1", scope, make_exp())
    with pytest.raises(guard, match="Eastern|offset"):
        bad.validate(scope)
    _auth(mod, scope).validate(scope)  # a genuine ET expiry still passes
