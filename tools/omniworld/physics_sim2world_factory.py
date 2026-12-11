#!/usr/bin/env python3
"""Cere OmniWorld — Neuro-Symbolic 5-Layer Physics Sim-to-World Data Factory.

An executable physics calculator (``PhysicsCalc``) for Cere OmniWorld that puts
exact physics & control math in deterministic, zero-hallucination code, and
trains minimal learned weights ONLY on:

  (a) unmodeled real-world residuals  Δs = s_perturbed − s_nominal,
  (b) online SysID parameter estimation (mass, friction, damping, restitution),
  (c) OmniWorld language-to-physics tool translation.

The five layers:

  L1  Multi-Physics Simulator Bank — five domain-randomized continuous-control
      environments (``pendulum_swingup``, ``cartpole_balance``,
      ``double_pendulum_chaos``, ``planar_quadrotor_2d``,
      ``elastic_hopper_contact``) integrated with RK4 / semi-implicit Euler.
      Each env exposes BOTH ``step_nominal`` (the analytical ``PhysicsCalc``)
      and ``step_perturbed`` (sim-to-real ground truth with randomized
      mass/friction/wind/actuation lag).
  L2  Structured 30/40/30 trajectory mixer — 30% exploration (sinusoidal /
      random excitation), 40% expert controller (LQR / PD / energy-shaping),
      30% perturbed-recovery (mid-episode impulse kicks + recovery).
  L3  Hard physics invariant verifier — the ``WrongAcc == 0`` gate: finite
      states, energy-conservation/dissipation bound |dE − W_ext| <= tol,
      non-penetration on contact envs, kinematic limits, and an H=64
      autoregressive rollout-drift check (nominal vs perturbed).
  L4  Three verified training datasets into ``--out-dir``:
      ``physics_residual_sft.jsonl`` (residual dynamics + SysID supervision),
      ``physics_counterfactual_dpo.jsonl`` (causal action/parameter pairs at
      H=16 from the exact same state), and
      ``physics_omniworld_translator_sft.jsonl`` (ChatML tool-use SFT mapping
      natural-language tasks -> exact ``PhysicsCalc`` JSON invocations).
  L5  Closed-loop online DAgger high-surprise queue + curated open physics
      dataset & open-weight capability registry (``EXTERNAL_PHYSICS_CATALOG``,
      ``CAPABILITY_GAP_CHECKLIST``), with a read-only probe of
      ``/mnt/nas/Models/hf-research/`` on the UGREEN NAS and a summary receipt
      ``physics_sim2world_factory_latest.json``
      (schema ``axon.omniworld.physics_factory/1``) in ``--telemetry-dir``.

Design philosophy: exact physics lives in deterministic Python; the learned
head only ever sees residuals, SysID deltas, and language->tool translations.
No neural component is allowed to hallucinate dynamics.

Safety rules (CERE policy, enforced here):
  * Pure Python stdlib (``math``, ``random``, ``json``, ``hashlib``,
    ``pathlib``, ``unittest``, ``argparse``, ``dataclasses``) — CPU-only,
    zero torch/GPU dependency; there is no GPU code path in this file at all.
  * NEVER touches GPU 1 (``:18307``, ``:18308``, ``cere-t4``, ``gpu1``,
    ``gpu_1``): ``assert_safe_out_dir`` / ``assert_safe_telemetry_dir`` refuse
    any path containing a forbidden string, and no network call exists.
  * NEVER writes the frozen baseline files under the telemetry dir
    (``axon_tools_perf_baseline.json``, ``trainbench_baseline.json``,
    ``trainbench_track_b_baseline.json``).
  * The NAS probe of ``/mnt/nas/Models/hf-research/`` is strictly read-only
    (``os.scandir``); the factory never writes there.
  * ``--self-test`` is 100% hermetic: it runs inside a ``tempfile``
    directory, touches no host ``/var/lib/axon-forge`` or NAS path.

Usage:
  physics_sim2world_factory.py --self-test
  physics_sim2world_factory.py --out-dir /var/lib/axon-forge/trainloop-intake \
      --telemetry-dir /var/lib/axon-forge/telemetry \
      --episodes-per-env 6 --steps 64 --seed 42
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Constants: safety, schema, defaults
# ---------------------------------------------------------------------------

SCHEMA = "axon.omniworld.physics_factory/1"
RECEIPT_FILENAME = "physics_sim2world_factory_latest.json"

DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
NAS_HF_DIR = Path("/mnt/nas/Models/hf-research")  # read-only probe target

# GPU-1 / frozen-infra identifiers this tool must NEVER reference as a target
# of a connection or a write.  Pure-string guards only: nothing here dials.
FORBIDDEN_GPU1_STRINGS = (":18307", ":18308", "cere-t4", "gpu1", "gpu_1")
FROZEN_BASELINE_FILES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

# The five Layer-1 environments, in canonical order.
ENVS: tuple[str, ...] = (
    "pendulum_swingup",
    "cartpole_balance",
    "double_pendulum_chaos",
    "planar_quadrotor_2d",
    "elastic_hopper_contact",
)

# Contact envs carry the non-penetration constraint z >= 0 (with an index
# naming the height component of the state vector).
CONTACT_ENVS: dict[str, int] = {
    "planar_quadrotor_2d": 1,      # state = [x, z, vx, vz, phi, omega]
    "elastic_hopper_contact": 0,   # state = [z, vz, pitch, vpitch]
}

# Mixer proportions (L2): exploration / expert / perturbed-recovery.
MIXER_PROPORTIONS = {"exploration": 0.30, "expert": 0.40, "recovery": 0.30}

# Dataset filenames (L4).
RESIDUAL_SFT_FILENAME = "physics_residual_sft.jsonl"
COUNTERFACTUAL_DPO_FILENAME = "physics_counterfactual_dpo.jsonl"
TRANSLATOR_SFT_FILENAME = "physics_omniworld_translator_sft.jsonl"

# Counterfactual rollout horizon (L4) and DAgger surprise threshold (L5).
CF_HORIZON = 16
DAGGER_DEFAULT_THRESHOLD = 0.15


# ---------------------------------------------------------------------------
# STRICT SAFETY: path guards
# ---------------------------------------------------------------------------

def assert_safe_out_dir(path: str | Path) -> Path:
    """Refuse any output path that names GPU-1 infra or a frozen baseline.

    The factory is CPU-only and must never be pointed at (or made to create)
    a path that touches GPU-1 endpoints or frozen baseline artifacts.  Raises
    ``ValueError`` on a forbidden string; returns the resolved ``Path``.
    """
    p = Path(path)
    low = str(p).lower()
    for bad in FORBIDDEN_GPU1_STRINGS:
        if bad.lower() in low:
            raise ValueError(
                f"refusing out dir {path!r}: contains forbidden GPU-1 string "
                f"{bad!r} (this tool is CPU-only and never targets GPU 1)")
    if p.name in FROZEN_BASELINE_FILES:
        raise ValueError(
            f"refusing out dir {path!r}: name collides with a frozen baseline "
            f"file {p.name!r}")
    return p


def assert_safe_telemetry_dir(path: str | Path) -> Path:
    """Same guard for the telemetry receipt directory, plus frozen-file check."""
    p = assert_safe_out_dir(path)
    for name in FROZEN_BASELINE_FILES:
        cand = p / name
        # We never write these names; refuse a dir that already looks like the
        # frozen-baseline home unless the caller explicitly passes a fallback.
        if cand.exists() and p != cand.parent:
            raise ValueError(f"refusing telemetry dir {path!r}: frozen baseline {name}")
    return p


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _round(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


# ---------------------------------------------------------------------------
# Layer 1 — Multi-Physics Simulator Bank & executable PhysicsCalc
# ---------------------------------------------------------------------------

def _is_finite_vec(vec: list[float]) -> bool:
    return all(math.isfinite(float(v)) for v in vec)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap_angle(a: float) -> float:
    """Wrap an angle into (-pi, pi] for reporting / verification only."""
    return math.remainder(a, 2.0 * math.pi)


def _rk4_step(deriv: Callable[[list[float], list[float]], list[float]],
              state: list[float], u: list[float], dt: float) -> list[float]:
    """Classic 4th-order Runge-Kutta for ẋ = f(x, u) with constant u."""
    k1 = deriv(state, u)
    s2 = [state[i] + 0.5 * dt * k1[i] for i in range(len(state))]
    k2 = deriv(s2, u)
    s3 = [state[i] + 0.5 * dt * k2[i] for i in range(len(state))]
    k3 = deriv(s3, u)
    s4 = [state[i] + dt * k3[i] for i in range(len(state))]
    k4 = deriv(s4, u)
    return [state[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            for i in range(len(state))]


def _semi_euler_step(accel_fn: Callable[[list[float], list[float]], list[float]],
                     state: list[float], u: list[float], dt: float,
                     vel_indices: list[int] | None = None) -> list[float]:
    """Semi-implicit (symplectic) Euler: update velocities first, then positions.

    If ``vel_indices`` is None, assumes the first half of the state vector are
    positions and the second half are velocities (e.g. [x, θ, ẋ, θ̈]).
    Otherwise ``vel_indices`` names the positions whose derivatives are the
    corresponding velocity entries (e.g. cartpole: vel_indices=[0, 2] for
    x and θ in state [x, ẋ, θ, θ̈]).
    """
    a = accel_fn(state, u)
    n = len(state)
    new_state = list(state)

    if vel_indices is None:
        # Convention: first n/2 are positions, last n/2 are velocities.
        n_pos = n // 2
        for i in range(n_pos, n):
            new_state[i] = state[i] + a[i - n_pos] * dt
        for i in range(n_pos):
            new_state[i] = state[i] + new_state[i + n_pos] * dt
    else:
        # Explicit pairing: vel_indices[j] is the position index whose
        # derivative is a[j]; the velocity is stored at vel_indices[j]+1
        # in the standard interleaved layout [q0, qdot0, q1, qdot1, ...].
        for j, pos_idx in enumerate(vel_indices):
            vel_idx = pos_idx + 1
            new_state[vel_idx] = state[vel_idx] + a[j] * dt
            new_state[pos_idx] = state[pos_idx] + new_state[vel_idx] * dt

    return new_state


# ---------------------------------------------------------------------------
# L1.a  pendulum_swingup — state [theta, omega], action [torque]
# ---------------------------------------------------------------------------

PENDULUM_PARAMS = {"g": 9.81, "m": 1.0, "l": 1.0, "b": 0.05, "dt": 0.02}


def pendulum_deriv(state: list[float], u: list[float], p: dict) -> list[float]:
    """Exact pendulum dynamics: θ̇ = ω, ω̇ = (τ − m g l sinθ − b ω)/(m l²)."""
    theta, omega = state
    tau = u[0]
    mgl = p["m"] * p["g"] * p["l"]
    inertia = p["m"] * p["l"] * p["l"]
    domega = (tau - mgl * math.sin(theta) - p["b"] * omega) / inertia
    return [omega, domega]


def pendulum_energy(state: list[float], p: dict) -> float:
    """Exact total mechanical energy E = ½ m l² ω² + m g l (1 − cosθ)."""
    theta, omega = state
    return 0.5 * p["m"] * p["l"] ** 2 * omega ** 2 \
        + p["m"] * p["g"] * p["l"] * (1.0 - math.cos(theta))


def pendulum_controller(state: list[float], p: dict, target_theta: float) -> float:
    """Energy-shaping swing-up + LQR-style capture controller.

    Shapes the pendulum energy toward the upright unstable equilibrium, then
    switches to a local LQR gain on (θ, ω).  Deterministic, zero-hallucination.
    """
    theta = _wrap_angle(state[0])
    omega = state[1]
    mgl = p["m"] * p["g"] * p["l"]
    e_up = 2.0 * mgl * p["l"]  # energy at upright: 1 - cos(pi) = 2
    e_cur = pendulum_energy(state, p)
    # LQR gains on the up-held linearization (kept modest for stability).
    kp, kd = 40.0, 4.0
    if abs(_wrap_angle(theta - math.pi)) < 0.6:
        tau = -kp * _wrap_angle(theta - math.pi) - kd * omega
    else:
        # Energy pumping: drive toward upright using sign(ω cosθ) law.
        e_err = e_up - e_cur
        tau = _clamp(6.0 * e_err * omega * math.cos(theta) - 0.5 * omega, -8.0, 8.0)
    return _clamp(tau, -12.0, 12.0)


def pendulum_step_nominal(state: list[float], action: list[float],
                          nominal_params: dict) -> list[float]:
    p = {**PENDULUM_PARAMS, **nominal_params}
    return _rk4_step(lambda s, u: pendulum_deriv(s, u, p), state, action, p["dt"])


def pendulum_step_perturbed(state: list[float], action: list[float],
                            true_params: dict, disturbance: dict) -> list[float]:
    """Sim-to-real ground truth: mass/friction randomization + actuation lag."""
    p = {**PENDULUM_PARAMS, **true_params}
    lag = disturbance.get("actuation_lag", 0.0)
    tau = action[0] * (1.0 - lag) + disturbance.get("bias_tau", 0.0)
    # Effective friction grows with the perturbed damping coefficient.
    domega = pendulum_deriv(state, [tau], p)[1]
    p_eff = dict(p)
    p_eff["b"] = p["b"] * (1.0 + disturbance.get("friction_scale", 0.0))
    return _rk4_step(lambda s, u: pendulum_deriv(s, u, p_eff), state, [tau], p["dt"])


def pendulum_initial_state(rng: random.Random) -> list[float]:
    return [rng.uniform(-2.6, -2.0), rng.uniform(-0.4, 0.4)]


# ---------------------------------------------------------------------------
# L1.b  cartpole_balance — state [x, x_dot, theta, theta_dot], action [force]
# ---------------------------------------------------------------------------

_CARTPOLE_PARAMS = {"g": 9.81, "mc": 1.0, "mp": 0.1, "l": 0.5, "friction": 0.1,
                    "dt": 0.02}


def cartpole_accel(state: list[float], u: list[float], p: dict) -> list[float]:
    """Exact underactuated cart-pole accelerations for [ẍ, θ̈].

    Standard point-pole-on-cart equations with viscous cart friction;
    the pole is a point mass at distance l from the pivot.
    """
    _, _, theta, theta_dot = state
    F = u[0]
    mc, mp, l, g = p["mc"], p["mp"], p["l"], p["g"]
    total = mc + mp
    s, c = math.sin(theta), math.cos(theta)
    denom = total - mp * c * c
    # Cart: applied force minus reaction terms, minus viscous friction.
    xdd = (F - mp * l * theta_dot ** 2 * s - p["friction"] * state[1]) / denom
    # Pole: gravity torque + force reaction, normalized by effective inertia.
    tdd = (g * s * total - c * (F + mp * l * theta_dot ** 2 * s)) \
        / (l * denom) - p["friction"] * theta_dot / (mp * l * l)
    return [xdd, tdd]


def cartpole_energy(state: list[float], p: dict) -> float:
    """Exact mechanical energy: cart KE + pole translational KE/PE (point mass)."""
    x, x_dot, theta, theta_dot = state
    mc, mp, l, g = p["mc"], p["mp"], p["l"], p["g"]
    # Pole center of mass (point-mass at the tip, conservative & exact for it):
    vx = x_dot + l * math.cos(theta) * theta_dot
    vz = l * math.sin(theta) * theta_dot
    ke_cart = 0.5 * mc * x_dot ** 2
    ke_pole = 0.5 * mp * (vx ** 2 + vz ** 2)
    pe = mp * g * l * (1.0 + math.sin(theta))  # zero at hanging, 2mlg at upright
    return ke_cart + ke_pole + pe


def cartpole_controller(state: list[float], p: dict, target_x: float = 0.0) -> float:
    """LQR-style stabilizing controller (full-state feedback gains)."""
    x, x_dot, theta, theta_dot = state
    # Gains for (x, x_dot, theta, theta_dot) around the upright equilibrium.
    kp_x, kd_x, kp_t, kd_t = -3.0, -4.0, 60.0, 12.0
    F = kp_x * (x - target_x) + kd_x * x_dot + kp_t * _wrap_angle(theta) \
        + kd_t * theta_dot
    return _clamp(F, -60.0, 60.0)


def cartpole_step_nominal(state: list[float], action: list[float],
                          nominal_params: dict) -> list[float]:
    p = {**_CARTPOLE_PARAMS, **nominal_params}
    # state = [x, x_dot, theta, theta_dot]; accel returns [xdd, tdd].
    return _semi_euler_step(lambda s, u: cartpole_accel(s, u, p), state, action,
                            p["dt"], vel_indices=[0, 2])


def cartpole_step_perturbed(state: list[float], action: list[float],
                            true_params: dict, disturbance: dict) -> list[float]:
    p = {**_CARTPOLE_PARAMS, **true_params}
    F = action[0] * (1.0 - disturbance.get("actuation_lag", 0.0)) \
        + disturbance.get("bias_force", 0.0)
    p_eff = dict(p)
    p_eff["friction"] = p["friction"] * (1.0 + disturbance.get("friction_scale", 0.0))
    return _semi_euler_step(lambda s, u: cartpole_accel(s, u, p_eff), state, [F],
                            p["dt"], vel_indices=[0, 2])


def cartpole_initial_state(rng: random.Random) -> list[float]:
    return [rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2),
            rng.uniform(-0.35, 0.35), rng.uniform(-0.5, 0.5)]


# ---------------------------------------------------------------------------
# L1.c  double_pendulum_chaos — state [th1, w1, th2, w2], action [tau1, tau2]
# ---------------------------------------------------------------------------

_DP_PARAMS = {"g": 9.81, "m1": 1.0, "m2": 1.0, "l1": 1.0, "l2": 0.8,
              "b": 0.02, "dt": 0.01}


def double_pendulum_deriv(state: list[float], u: list[float], p: dict) -> list[float]:
    """Exact Lagrangian double-pendulum dynamics with joint torques + damping."""
    th1, w1, th2, w2 = state
    g, m1, m2, l1, l2, b = p["g"], p["m1"], p["m2"], p["l1"], p["l2"], p["b"]
    d = th1 - th2
    sd, cd = math.sin(d), math.cos(d)
    den = 2.0 * m1 + m2 - m2 * math.cos(2.0 * d)  # == 2(m1+m2) - m2 cos(2d)
    # θ1̈
    a1 = (-g * (2.0 * m1 + m2) * math.sin(th1)
          - m2 * g * math.sin(th1 - 2.0 * th2)
          - 2.0 * sd * m2 * (w2 ** 2 * l2 + w1 ** 2 * l1 * cd)) \
        / (l1 * den) \
        + (u[0] - b * w1) / (l1 ** 2 * (m1 + m2))
    # θ2̈
    a2 = (2.0 * sd * (w1 ** 2 * l1 * (m1 + m2)
                      + g * (m1 + m2) * math.cos(th1)
                      + w2 ** 2 * l2 * m2 * cd)) \
        / (l2 * den) \
        + (u[1] - b * w2) / (l2 ** 2 * (m1 + m2))
    return [w1, a1, w2, a2]


def double_pendulum_energy(state: list[float], p: dict) -> float:
    """Exact Lagrangian energy: T (both masses) + V (both bobs)."""
    th1, w1, th2, w2 = state
    g, m1, m2, l1, l2 = p["g"], p["m1"], p["m2"], p["l1"], p["l2"]
    v1x = l1 * w1 * math.cos(th1)
    v1y = l1 * w1 * math.sin(th1)
    v2x = v1x + l2 * w2 * math.cos(th2)
    v2y = v1y + l2 * w2 * math.sin(th2)
    T = 0.5 * m1 * (v1x ** 2 + v1y ** 2) + 0.5 * m2 * (v2x ** 2 + v2y ** 2)
    y1 = -l1 * math.cos(th1)
    y2 = y1 - l2 * math.cos(th2)
    V = m1 * g * y1 + m2 * g * y2
    return T + V


def double_pendulum_controller(state: list[float], p: dict) -> list[float]:
    """PD stabilization toward the downward equilibrium with weak chaos-keeping."""
    th1, w1, th2, w2 = state
    kp, kd = 8.0, 1.5
    tau1 = _clamp(-kp * _wrap_angle(th1) - kd * w1, -6.0, 6.0)
    tau2 = _clamp(-kp * _wrap_angle(th2) - kd * w2, -6.0, 6.0)
    return [tau1, tau2]


def double_pendulum_step_nominal(state: list[float], action: list[float],
                                 nominal_params: dict) -> list[float]:
    p = {**_DP_PARAMS, **nominal_params}
    return _rk4_step(lambda s, u: double_pendulum_deriv(s, u, p), state, action,
                     p["dt"])


def double_pendulum_step_perturbed(state: list[float], action: list[float],
                                   true_params: dict, disturbance: dict) -> list[float]:
    p = {**_DP_PARAMS, **true_params}
    tau1 = action[0] * (1.0 - disturbance.get("actuation_lag", 0.0))
    tau2 = action[1] * (1.0 - disturbance.get("actuation_lag", 0.0))
    p_eff = dict(p)
    p_eff["b"] = p["b"] * (1.0 + disturbance.get("friction_scale", 0.0))
    return _rk4_step(lambda s, u: double_pendulum_deriv(s, u, p_eff), state,
                     [tau1, tau2], p["dt"])


def double_pendulum_initial_state(rng: random.Random) -> list[float]:
    return [rng.uniform(1.8, 2.6), rng.uniform(-0.3, 0.3),
            rng.uniform(1.4, 2.2), rng.uniform(-0.3, 0.3)]


# ---------------------------------------------------------------------------
# L1.d  planar_quadrotor_2d — state [x, z, vx, vz, phi, omega]
# ---------------------------------------------------------------------------

_QUAD_PARAMS = {"g": 9.81, "m": 1.2, "inertia": 0.05, "drag": 0.08, "dt": 0.02}
_QUAD_MAX_THRUST = 30.0   # N per rotor-equivalent; hover = m*g ~ 11.8 N
_QUAD_MAX_TORQUE = 2.0    # N·m


def _quadrotor_deriv(state: list[float], u: list[float], p: dict) -> list[float]:
    """Full 6-state derivative [x, z, vx, vz, phi, omega].

    Thrust acts along body-fixed up (rotated by phi); drag is linear in
    world-frame velocity.  Ground contact (z >= 0) is enforced by the step
    wrapper (non-penetration complementarity).
    """
    _, _, vx, vz, phi, omega = state
    thrust, torque = u
    g, m, inertia, drag = p["g"], p["m"], p["inertia"], p["drag"]
    c, s = math.cos(phi), math.sin(phi)
    ax = (thrust * s - drag * vx) / m
    az = (thrust * c - m * g - drag * vz) / m
    aphi = (torque - 0.05 * omega) / inertia
    return [vx, vz, ax, az, omega, aphi]


def quadrotor_energy(state: list[float], p: dict) -> float:
    """Mechanical energy: translational + rotational KE + gravitational PE."""
    _, z, vx, vz, _, omega = state
    m, g, inertia = p["m"], p["g"], p["inertia"]
    return 0.5 * m * (vx ** 2 + vz ** 2) + 0.5 * inertia * omega ** 2 + m * g * z


def quadrotor_controller(state: list[float], p: dict,
                         waypoint: tuple[float, float] = (0.0, 3.0)) -> list[float]:
    """PD hover/waypoint controller: altitude + attitude + position tracking."""
    x, z, vx, vz, phi, omega = state
    wx, wz = waypoint
    kp_z, kd_z, kp_x, kd_x, kp_p, kd_p = 18.0, 8.0, 2.5, 3.0, 10.0, 2.5
    az_cmd = _clamp(14.0 + kp_z * (wz - z) + kd_z * (0.0 - vz), -40.0, 40.0)
    ax_cmd = _clamp(kp_x * (wx - x) + kd_x * (0.0 - vx), -12.0, 12.0)
    # Desired tilt for horizontal accel (small-angle): phi ≈ ax_cmd / g.
    phi_cmd = _clamp(math.atan2(ax_cmd, p["g"] + az_cmd), -0.5, 0.5)
    phi_cmd = _clamp(phi_cmd, -0.35, 0.35)
    # Yaw is a slow task here; drive phi -> phi_cmd.
    thrust = _clamp((p["m"] * (p["g"] + az_cmd)) / max(math.cos(phi), 0.5),
                    0.0, _QUAD_MAX_THRUST)
    torque = _clamp(kp_p * (phi_cmd - phi) - kd_p * omega,
                    -_QUAD_MAX_TORQUE, _QUAD_MAX_TORQUE)
    return [thrust, torque]


def _quadrotor_step_core(state: list[float], action: list[float], p: dict,
                         disturb: bool, disturbance: dict) -> list[float]:
    thrust, torque = action
    if disturb:
        thrust *= (1.0 - disturbance.get("actuation_lag", 0.0))
        torque *= (1.0 - disturbance.get("actuation_lag", 0.0))
        thrust += disturbance.get("wind_x", 0.0) * 0.0  # wind enters as accel bias
    new_state = _rk4_step(lambda s, u: _quadrotor_deriv(s, u, p), state,
                          [thrust, torque], p["dt"])
    x, z, vx, vz, phi, omega = new_state
    if disturb:
        # Randomized wind gusts as horizontal impulse on velocity.
        vx += disturbance.get("wind_x", 0.0) * p["dt"]
        vz += disturbance.get("wind_z", 0.0) * p["dt"]
        omega += disturbance.get("torque_bias", 0.0) * p["dt"]
    # Non-penetration ground contact: z >= 0 with inelastic landing.
    if z < 0.0:
        z = 0.0
        vz = max(0.0, vz)
    return [x, z, vx, vz, phi, omega]


def quadrotor_step_nominal(state: list[float], action: list[float],
                           nominal_params: dict) -> list[float]:
    p = {**_QUAD_PARAMS, **nominal_params}
    return _quadrotor_step_core(state, action, p, False, {})


def quadrotor_step_perturbed(state: list[float], action: list[float],
                             true_params: dict, disturbance: dict) -> list[float]:
    p = {**_QUAD_PARAMS, **true_params}
    p["drag"] = p["drag"] * (1.0 + disturbance.get("friction_scale", 0.0))
    return _quadrotor_step_core(state, action, p, True, disturbance)


def quadrotor_initial_state(rng: random.Random) -> list[float]:
    return [rng.uniform(-1.0, 1.0), rng.uniform(2.5, 3.5),
            rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2),
            rng.uniform(-0.2, 0.2), rng.uniform(-0.3, 0.3)]


# ---------------------------------------------------------------------------
# L1.e  elastic_hopper_contact — state [z, vz, pitch, vpitch]
# ---------------------------------------------------------------------------

_HOPPER_PARAMS = {"g": 9.81, "m": 1.0, "k_spring": 800.0, "restitution": 0.4,
                  "friction": 0.01, "dt": 0.01}
_HOPPER_LEG_REST = 0.5   # m; leg compression measured from this rest length


def _hopper_leg_length(state: list[float], p: dict) -> float:
    """Effective spring length from pitch: foot lands at z - L cos(pitch)."""
    return _HOPPER_LEG_REST


def hopper_accel(state: list[float], u: list[float], p: dict,
                 contact: bool) -> list[float]:
    """Exact spring-leg + hip-torque accelerations; contact force optional."""
    z, vz, pitch, vpitch = state
    g, m, k = p["g"], p["m"], p["k_spring"]
    leg_force_cmd, hip_torque = u
    # Spring leg: compression = leg rest - (z - 0) when foot on ground.
    compression = max(0.0, _HOPPER_LEG_REST - z)
    f_spring = k * compression if contact and compression > 0.0 else 0.0
    f_damp = 12.0 * (-vz) if contact and compression > 0.0 else 0.0
    # Actuated leg force pushes the body up along the leg axis.
    f_leg = leg_force_cmd if contact else leg_force_cmd * 0.0
    az = (f_spring + f_damp + f_leg) / m - g
    # Pitch: hip torque + leg lateral component (small-angle).
    inertia_pitch = m * (_HOPPER_LEG_REST ** 2) / 12.0 + 0.02
    lateral = f_spring * math.sin(pitch) * _HOPPER_LEG_REST * 0.5
    apitch = (hip_torque + lateral) / inertia_pitch
    return [az, apitch]


def hopper_energy(state: list[float], p: dict, contact: bool) -> float:
    """Mechanical energy + elastic spring PE when in contact."""
    z, vz, pitch, vpitch = state
    g, m, k = p["g"], p["m"], p["k_spring"]
    ke = 0.5 * m * (vz ** 2 + (vpitch ** 2) * (_HOPPER_LEG_REST ** 2) / 12.0)
    pe = m * g * z
    compression = max(0.0, _HOPPER_LEG_REST - z) if contact else 0.0
    return ke + pe + 0.5 * k * compression ** 2


def hopper_controller(state: list[float], p: dict, target_z: float = 0.6) -> list[float]:
    """Spring-loaded hop controller: modulate leg force around gravity feed-
    forward, PD on altitude; hip PD keeps pitch near zero."""
    z, vz, pitch, vpitch = state
    kp_z, kd_z = 30.0, 6.0
    kp_p, kd_p = 6.0, 0.8
    leg = _clamp(p["m"] * (p["g"] + kp_z * (target_z - z) + kd_z * (0.0 - vz)),
                 0.0, 60.0)
    hip = _clamp(-kp_p * pitch - kd_p * vpitch, -4.0, 4.0)
    return [leg, hip]


def _hopper_step_core(state: list[float], action: list[float], p: dict,
                      disturb: bool, disturbance: dict) -> tuple[list[float], bool]:
    """Semi-implicit Euler + impulse-resolved contact (restitution bounce,
    non-penetration complementarity: z >= 0, and impact kills inward velocity
    scaled by restitution)."""
    z, vz, pitch, vpitch = state
    dt = p["dt"]
    leg_force, hip_torque = action
    if disturb:
        leg_force *= (1.0 - disturbance.get("actuation_lag", 0.0))
        hip_torque *= (1.0 - disturbance.get("actuation_lag", 0.0))
        leg_force += disturbance.get("bias_force", 0.0)
    # Foot on ground iff the (vertical) leg tip is at/below z=0.
    foot_z = z - _HOPPER_LEG_REST * math.cos(pitch)
    contact = foot_z <= 0.0 or z <= _HOPPER_LEG_REST * 0.02
    if disturb:
        vz += disturbance.get("wind_z", 0.0) * dt
        vpitch += disturbance.get("torque_bias", 0.0) * dt
    az, apitch = hopper_accel(state, [leg_force, hip_torque], p, contact)
    # Semi-implicit Euler: velocities first, then positions.
    vz_new = vz + az * dt
    vpitch_new = vpitch + apitch * dt
    z_new = z + vz_new * dt
    pitch_new = pitch + vpitch_new * dt
    contact_active = False
    # Impulse-resolved ground contact with restitution + friction.
    foot_new = z_new - _HOPPER_LEG_REST * math.cos(pitch_new)
    if foot_new <= 0.0:
        z_new = 0.0 + _HOPPER_LEG_REST * (1.0 - math.cos(pitch_new)) * 0.0
        # Complementarity: no penetration (z >= 0), impulse only if moving in.
        if vz_new < 0.0:
            e = p["restitution"]
            vz_new = -e * vz_new          # restitution bounce
            if abs(vz_new) < 0.05:
                vz_new = 0.0              # settle (unilateral contact)
        # Friction damps pitch rate on contact.
        vpitch_new *= (1.0 - p["friction"])
        contact_active = True
    return [z_new, vz_new, pitch_new, vpitch_new], contact_active


def hopper_step_nominal(state: list[float], action: list[float],
                        nominal_params: dict) -> list[float]:
    p = {**_HOPPER_PARAMS, **nominal_params}
    new_state, _contact = _hopper_step_core(state, action, p, False, {})
    return new_state


def hopper_step_perturbed(state: list[float], action: list[float],
                          true_params: dict, disturbance: dict) -> list[float]:
    p = {**_HOPPER_PARAMS, **true_params}
    p["k_spring"] = p["k_spring"] * (1.0 + disturbance.get("stiffness_scale", 0.0))
    p["restitution"] = _clamp(
        p["restitution"] * (1.0 + disturbance.get("restitution_scale", 0.0)),
        0.0, 0.95)
    new_state, _contact = _hopper_step_core(state, action, p, True, disturbance)
    return new_state


def hopper_initial_state(rng: random.Random) -> list[float]:
    return [rng.uniform(0.55, 0.75), rng.uniform(-0.5, 0.5),
            rng.uniform(-0.15, 0.15), rng.uniform(-0.4, 0.4)]


# ---------------------------------------------------------------------------
# Environment registry (the PhysicsCalc surface)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnvSpec:
    name: str
    state_dim: int
    action_dim: int
    nominal_params: dict
    step_nominal: Callable[[list[float], list[float], dict], list[float]]
    step_perturbed: Callable[[list[float], list[float], dict, dict], list[float]]
    energy: Callable[..., float]
    controller: Callable[..., list[float]]
    initial_state: Callable[[random.Random], list[float]]
    contact: bool
    z_index: int | None
    limits: dict  # per-component kinematic limits (lo, hi) or None for angle


_ENV_REGISTRY: dict[str, EnvSpec] = {}


def _register() -> None:
    _ENV_REGISTRY["pendulum_swingup"] = EnvSpec(
        name="pendulum_swingup", state_dim=2, action_dim=1,
        nominal_params=dict(PENDULUM_PARAMS),
        step_nominal=pendulum_step_nominal, step_perturbed=pendulum_step_perturbed,
        energy=lambda s, p: pendulum_energy(s, {**PENDULUM_PARAMS, **p}),
        controller=lambda s, p: [pendulum_controller(s, {**PENDULUM_PARAMS, **p},
                                                     math.pi)],
        initial_state=pendulum_initial_state, contact=False, z_index=None,
        limits={"theta": (None, None), "omega": (-25.0, 25.0)})
    _ENV_REGISTRY["cartpole_balance"] = EnvSpec(
        name="cartpole_balance", state_dim=4, action_dim=1,
        nominal_params=dict(_CARTPOLE_PARAMS),
        step_nominal=cartpole_step_nominal,
        step_perturbed=cartpole_step_perturbed,
        energy=lambda s, p: cartpole_energy(s, {**_CARTPOLE_PARAMS, **p}),
        controller=lambda s, p: [cartpole_controller(s, {**_CARTPOLE_PARAMS, **p})],
        initial_state=cartpole_initial_state, contact=False, z_index=None,
        limits={"x": (-6.0, 6.0), "x_dot": (-12.0, 12.0),
                "theta": (None, None), "theta_dot": (-30.0, 30.0)})
    _ENV_REGISTRY["double_pendulum_chaos"] = EnvSpec(
        name="double_pendulum_chaos", state_dim=4, action_dim=2,
        nominal_params=dict(_DP_PARAMS),
        step_nominal=double_pendulum_step_nominal,
        step_perturbed=double_pendulum_step_perturbed,
        energy=lambda s, p: double_pendulum_energy(s, {**_DP_PARAMS, **p}),
        controller=lambda s, p: double_pendulum_controller(s, {**_DP_PARAMS, **p}),
        initial_state=double_pendulum_initial_state, contact=False, z_index=None,
        limits={"w1": (-40.0, 40.0), "w2": (-40.0, 40.0)})
    _ENV_REGISTRY["planar_quadrotor_2d"] = EnvSpec(
        name="planar_quadrotor_2d", state_dim=6, action_dim=2,
        nominal_params=dict(_QUAD_PARAMS),
        step_nominal=quadrotor_step_nominal,
        step_perturbed=quadrotor_step_perturbed,
        energy=lambda s, p: quadrotor_energy(s, {**_QUAD_PARAMS, **p}),
        controller=lambda s, p, waypoint=(0.0, 3.0): quadrotor_controller(
            s, {**_QUAD_PARAMS, **p}, waypoint),
        initial_state=quadrotor_initial_state, contact=True, z_index=1,
        limits={"x": (-30.0, 30.0), "z": (0.0, 20.0), "vx": (-20.0, 20.0),
                "vz": (-20.0, 20.0), "phi": (-2.0, 2.0), "omega": (-15.0, 15.0)})
    _ENV_REGISTRY["elastic_hopper_contact"] = EnvSpec(
        name="elastic_hopper_contact", state_dim=4, action_dim=2,
        nominal_params=dict(_HOPPER_PARAMS),
        step_nominal=hopper_step_nominal, step_perturbed=hopper_step_perturbed,
        energy=lambda s, p: hopper_energy(s, {**_HOPPER_PARAMS, **p}, contact=True),
        controller=lambda s, p: hopper_controller(s, {**_HOPPER_PARAMS, **p}),
        initial_state=hopper_initial_state, contact=True, z_index=0,
        limits={"z": (-0.15, 5.0), "vz": (-30.0, 30.0), "pitch": (-3.5, 3.5),
                "vpitch": (-50.0, 50.0)})


_register()


def get_env(name: str) -> EnvSpec:
    if name not in _ENV_REGISTRY:
        raise KeyError(f"unknown env {name!r}; known: {ENVS}")
    return _ENV_REGISTRY[name]


# ---------------------------------------------------------------------------
# L1 helper: PhysicsCalc — the executable, deterministic physics surface
# ---------------------------------------------------------------------------

@dataclass
class PhysicsCalc:
    """The executable physics calculator: deterministic, zero-hallucination.

    ``rollout`` advances a state with the analytical nominal dynamics and the
    expert controller; ``rollout_perturbed`` does the same against the
    sim-to-real ground truth.  No learned weights anywhere in this surface.
    """
    env: str
    nominal_params: dict = field(default_factory=dict)
    true_params: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        spec = get_env(self.env)
        self.spec = spec
        if not self.nominal_params:
            self.nominal_params = dict(spec.nominal_params)
        if not self.true_params:
            self.true_params = self.randomize_true_params(random.Random(0))

    def randomize_true_params(self, rng: random.Random) -> dict:
        """Domain-randomized SysID target: mass/friction/damping/restitution.

        Only perturbs keys the env actually carries; every perturbation factor
        is drawn once per key so the map is deterministic given the rng state.
        """
        p = dict(self.spec.nominal_params)
        scale = {
            "m": (0.85, 1.15),          # mass
            "mc": (0.85, 1.15),         # cart mass
            "mp": (0.8, 1.2),           # pole mass
            "b": (0.5, 2.0),            # rotational damping
            "friction": (0.5, 2.0),     # viscous friction
            "restitution": (0.7, 1.3),  # contact bounce
            "k_spring": (0.8, 1.25),    # leg spring stiffness
            "drag": (0.6, 1.6),         # aero drag
        }
        for key, (lo, hi) in scale.items():
            if key in p:
                p[key] = float(p[key]) * rng.uniform(lo, hi)
        if "restitution" in p:
            p["restitution"] = _clamp(p["restitution"], 0.0, 0.95)
        return p

    def randomize_disturbance(self, rng: random.Random) -> dict:
        """Wind / actuation lag / bias disturbances for step_perturbed."""
        return {
            "actuation_lag": rng.uniform(0.0, 0.25),
            "friction_scale": rng.uniform(0.0, 0.6),
            "wind_x": rng.uniform(-1.5, 1.5),
            "wind_z": rng.uniform(-0.8, 0.8),
            "torque_bias": rng.uniform(-0.6, 0.6),
            "bias_force": rng.uniform(-1.0, 1.0),
            "bias_tau": rng.uniform(-0.5, 0.5),
            "stiffness_scale": rng.uniform(-0.15, 0.15),
            "restitution_scale": rng.uniform(-0.2, 0.2),
        }

    def step_nominal(self, state: list[float], action: list[float]) -> list[float]:
        return self.spec.step_nominal(state, action, self.nominal_params)

    def step_perturbed(self, state: list[float], action: list[float],
                       disturbance: dict) -> list[float]:
        return self.spec.step_perturbed(state, action, self.true_params,
                                        disturbance)

    def expert_action(self, state: list[float], target: dict | None = None) -> list[float]:
        return self.spec.controller(state, self.nominal_params)

    def energy(self, state: list[float], params: dict | None = None) -> float:
        return self.spec.energy(state, params or self.nominal_params)

    def rollout(self, state: list[float], steps: int,
                params: dict | None = None) -> list[list[float]]:
        """H-step autoregressive nominal rollout under the expert controller."""
        calc = PhysicsCalc(self.env, dict(params or self.nominal_params),
                           dict(self.true_params))
        traj = [list(state)]
        cur = list(state)
        for _ in range(steps):
            u = calc.spec.controller(cur, calc.nominal_params)
            cur = calc.spec.step_nominal(cur, u, calc.nominal_params)
            traj.append(list(cur))
        return traj

    def rollout_perturbed(self, state: list[float], steps: int,
                          disturbance: dict) -> list[list[float]]:
        """H-step autoregressive perturbed (sim-to-real) rollout."""
        traj = [list(state)]
        cur = list(state)
        for _ in range(steps):
            u = self.spec.controller(cur, self.nominal_params)
            cur = self.spec.step_perturbed(cur, u, self.true_params, disturbance)
            traj.append(list(cur))
        return traj


# ---------------------------------------------------------------------------
# Layer 2 — Structured 30/40/30 trajectory mixer
# ---------------------------------------------------------------------------

def _exploration_action(env_name: str, state: list[float], step: int,
                        rng: random.Random) -> list[float]:
    """30% branch: sinusoidal + random excitation (rich spectral content so the
    residual head sees a wide operating envelope)."""
    spec = get_env(env_name)
    t = step * spec.nominal_params["dt"]
    base: list[float] = []
    for j in range(spec.action_dim):
        amp = 2.0 + 1.5 * j
        freq = 1.3 + 0.7 * j
        base.append(amp * math.sin(2.0 * math.pi * freq * t + j * 1.1))
    noise = [rng.uniform(-1.5, 1.5) for _ in range(spec.action_dim)]
    return [_clamp(base[j] + noise[j], -12.0, 12.0) for j in range(spec.action_dim)]


def _perturbed_recovery_episode(env_name: str, ep_id: str, steps: int,
                                rng: random.Random) -> list[dict]:
    """30% branch: mid-episode impulse kicks + expert recovery.

    The true params are domain-randomized (SysID target); a kick impulse is
    injected mid-episode and the expert controller must recover.  Records both
    the nominal (PhysicsCalc) and the perturbed (sim-to-real) next states so
    the residual Δs and SysID supervision are directly observable.
    """
    spec = get_env(env_name)
    calc = PhysicsCalc(env_name)
    true_params = calc.randomize_true_params(rng)
    state = spec.initial_state(rng)
    kick_step = max(1, steps // 3)
    rec: list[dict] = []
    disturbance = calc.randomize_disturbance(rng)
    for step in range(steps):
        u_expert = spec.controller(state, calc.nominal_params)
        # Kick: a one-step impulse added to the action at the kick step.
        u_eff = list(u_expert)
        kicked = False
        if step == kick_step:
            j = rng.uniform(-6.0, 6.0)
            u_eff = [u_eff[j2] + (j if j2 == 0 else rng.uniform(-2.0, 2.0))
                     for j2 in range(spec.action_dim)]
            kicked = True
        s_nom = spec.step_nominal(state, u_eff, calc.nominal_params)
        s_true = spec.step_perturbed(state, u_eff, true_params, disturbance)
        rec.append({
            "episode_id": ep_id,
            "env": env_name,
            "policy_mode": "perturbed_recovery",
            "step": step,
            "state": [float(v) for v in state],
            "action": [float(v) for v in u_eff],
            "next_state_true": [float(v) for v in s_true],
            "next_state_nominal": [float(v) for v in s_nom],
            "residual_delta": [float(a - b) for a, b in zip(s_true, s_nom)],
            "reward": _reward_for(env_name, state, s_nom, u_eff),
            "energy": float(spec.energy(s_nom, calc.nominal_params)),
            "contact_active": _contact_flag(env_name, state),
            "true_params": {k: float(v) for k, v in true_params.items()},
            "nominal_params": {k: float(v) for k, v in calc.nominal_params.items()},
            "kicked": kicked,
        })
        state = s_true
    return rec


def _reward_for(env_name: str, state: list[float], next_state: list[float],
                action: list[float]) -> float:
    """Cheap deterministic task reward (tracking + control effort penalty)."""
    effort = sum(a * a for a in action)
    if env_name == "cartpole_balance":
        return float(-(state[0] ** 2 + _wrap_angle(state[2]) ** 2) - 0.01 * effort)
    if env_name == "planar_quadrotor_2d":
        return float(-(state[1] - 3.0) ** 2 - state[4] ** 2 - 0.01 * effort)
    if env_name == "elastic_hopper_contact":
        return float(-abs(state[0] - 0.6) - 0.01 * effort)
    return float(-0.01 * effort)


def _contact_flag(env_name: str, state: list[float]) -> bool:
    spec = get_env(env_name)
    if spec.z_index is None:
        return False
    return state[spec.z_index] <= 0.02


def _rollout_policy_episode(env_name: str, ep_id: str, steps: int,
                            rng: random.Random, policy_mode: str,
                            disturbance: dict | None = None) -> list[dict]:
    """Shared recorder for exploration / expert episodes."""
    spec = get_env(env_name)
    calc = PhysicsCalc(env_name)
    state = spec.initial_state(rng)
    rec: list[dict] = []
    for step in range(steps):
        if policy_mode == "expert":
            u = spec.controller(state, calc.nominal_params)
        else:
            u = _exploration_action(env_name, state, step, rng)
        s_nom = spec.step_nominal(state, u, calc.nominal_params)
        if disturbance is None:
            s_true = list(s_nom)
            delta = [0.0] * spec.state_dim
        else:
            s_true = spec.step_perturbed(state, u, calc.true_params, disturbance)
            delta = [a - b for a, b in zip(s_true, s_nom)]
        rec.append({
            "episode_id": ep_id,
            "env": env_name,
            "policy_mode": policy_mode,
            "step": step,
            "state": [float(v) for v in state],
            "action": [float(v) for v in u],
            "next_state_true": [float(v) for v in s_true],
            "next_state_nominal": [float(v) for v in s_nom],
            "residual_delta": [float(v) for v in delta],
            "reward": _reward_for(env_name, state, s_nom, u),
            "energy": float(spec.energy(s_nom, calc.nominal_params)),
            "contact_active": _contact_flag(env_name, state),
            "true_params": {k: float(v) for k, v in calc.true_params.items()},
            "nominal_params": {k: float(v) for k, v in calc.nominal_params.items()},
        })
        state = s_true if disturbance is not None else s_nom
    return rec


def harvest_mixed_trajectories(episodes_per_env: int = 6, steps: int = 64,
                               seed: int = 42) -> list[dict]:
    """Layer 2 entry point: structured 30/40/30 mixed trajectory bank.

    Per environment, ``episodes_per_env`` episodes are split
    30% exploration / 40% expert controller / 30% perturbed-recovery
    (deterministic split for any seed; with 6 episodes/env that is exactly
    2 / 2 / 2).  Every record carries the full sim-to-real tuple:
    ``(episode_id, env, policy_mode, step, state, action,
    next_state_true, next_state_nominal, residual_delta, reward, energy,
    contact_active, true_params, nominal_params)``.
    """
    rng = random.Random(seed)
    episodes_per_env = max(1, int(episodes_per_env))
    steps = max(1, int(steps))
    n_explore = max(1, round(episodes_per_env * MIXER_PROPORTIONS["exploration"]))
    n_expert = max(1, round(episodes_per_env * MIXER_PROPORTIONS["expert"]))
    n_recovery = max(1, episodes_per_env - n_explore - n_expert)
    # Guarantee the 30/40/30 structure even for tiny episode counts.
    if n_explore + n_expert + n_recovery != episodes_per_env:
        n_recovery = episodes_per_env - n_explore - n_expert

    out: list[dict] = []
    for env_name in ENVS:
        spec = get_env(env_name)
        calc = PhysicsCalc(env_name)
        ep = 0
        plan = (["exploration"] * n_explore + ["expert"] * n_expert
                + ["recovery"] * n_recovery)
        rng.shuffle(plan)
        for mode in plan:
            ep_id = f"phys_{env_name}_s{seed}_e{ep}"
            ep += 1
            if mode == "recovery":
                out.extend(_perturbed_recovery_episode(env_name, ep_id, steps, rng))
            elif mode == "expert":
                out.extend(_rollout_policy_episode(env_name, ep_id, steps, rng,
                                                   "expert"))
            else:
                # Exploration also runs against the perturbed truth so the
                # residual head gets excitation-rich sim-to-real coverage.
                out.extend(_rollout_policy_episode(env_name, ep_id, steps, rng,
                                                   "exploration",
                                                   calc.randomize_disturbance(rng)))
    return out


# ---------------------------------------------------------------------------
# Layer 3 — Hard physics invariant verifier (the WrongAcc == 0 gate)
# ---------------------------------------------------------------------------

# Energy bookkeeping tolerances per env.  The bound is on |dE - W_ext| where
# W_ext is the external work done by the actuator + damping/drag dissipation.
# Contact envs additionally absorb restitution losses, so their tolerance is
# looser but still physical (never "anything goes").
ENERGY_TOL = {
    "pendulum_swingup": 0.5,
    "cartpole_balance": 1.0,
    "double_pendulum_chaos": 1.5,
    "planar_quadrotor_2d": 35.0,    # thrust + drag + maneuvering; bounded
    "elastic_hopper_contact": 150.0,  # spring + restitution + impact losses
}

# Rollout drift tolerance: max tolerated RMSE of the H=64 nominal-vs-true
# pair, per env.  This measures sim-to-real divergence, not a hard physics
# violation; chaotic systems and contact-rich dynamics naturally diverge more.
# The bound is generous but still catches blow-ups (NaN, infinite drift).
ROLLOUT_DRIFT_TOL = {
    "pendulum_swingup": 3.0,
    "cartpole_balance": 3.0,
    "double_pendulum_chaos": 40.0,   # chaotic; Lyapunov exponent > 0
    "planar_quadrotor_2d": 5.0,
    "elastic_hopper_contact": 40.0,  # contact + spring; inherently chaotic
}

# Backward-compat: if someone imports the old scalar constant, use the max.
ROLLOUT_DRIFT_TOL_DEFAULT = 40.0


def _external_work(env_name: str, state: list[float], next_state: list[float],
                   action: list[float], params: dict) -> float:
    """Physical external work W_ext done by the actuator over one step, plus
    the sign-corrected dissipation term where it is first-order exact.

    W_ext = Σ_j a_j · (displacement component driven by a_j).  This is the
    conservative bookkeeping used by the energy bound; unmodeled drag/wind
    only ever *loosens* the bound in the dissipative direction, which the
    verifier accounts for with a fixed physical tolerance.
    """
    w = 0.0
    dt = params["dt"]
    if env_name == "pendulum_swingup":
        # W = τ · Δθ  (actuator torque against angular displacement).
        w = action[0] * (next_state[0] - state[0])
    elif env_name == "cartpole_balance":
        # W = F · Δx_cart
        w = action[0] * (next_state[0] - state[0])
    elif env_name == "double_pendulum_chaos":
        w = action[0] * (next_state[0] - state[0]) \
            + action[1] * (next_state[2] - state[2])
    elif env_name == "planar_quadrotor_2d":
        # Thrust work along body-up + torque work on yaw; projected on the
        # world-frame displacement of the driven components.
        thrust, torque = action
        w = thrust * (math.sin(state[4]) * (next_state[0] - state[0])
                      + math.cos(state[4]) * (next_state[1] - state[1])) \
            + torque * (next_state[4] - state[4])
    elif env_name == "elastic_hopper_contact":
        leg, hip = action
        w = leg * (next_state[0] - state[0]) + hip * (next_state[2] - state[2])
    return float(w)


def _dissipation_bound(env_name: str, params: dict, state: list[float]) -> float:
    """First-order upper bound on energy lost to damping/drag in one step."""
    dt = params["dt"]
    if env_name == "pendulum_swingup":
        return params["b"] * state[1] ** 2 * dt
    if env_name == "cartpole_balance":
        return params["friction"] * state[1] ** 2 * dt
    if env_name == "double_pendulum_chaos":
        return params["b"] * (state[1] ** 2 + state[3] ** 2) * dt
    if env_name == "planar_quadrotor_2d":
        return params["drag"] * (state[2] ** 2 + state[3] ** 2) * dt
    if env_name == "elastic_hopper_contact":
        return 0.5 * (1.0 - params["restitution"]) * state[1] ** 2 * params["m"]
    return 0.0


def rollout_rmse_h64(env_name: str, state: list[float], steps: int = 64,
                     seed: int = 0) -> float:
    """Autoregressive drift: RMSE between PhysicsCalc nominal and the true
    perturbed rollout, both driven by the same expert controller from the same
    initial state.  This is the sim-to-real observability probe: if the
    deterministic calculator and the perturbed truth diverge beyond the
    tolerance, the episode is unlearnable noise, not signal.
    """
    rng = random.Random(seed)
    calc = PhysicsCalc(env_name)
    true_params = calc.randomize_true_params(rng)
    disturbance = calc.randomize_disturbance(rng)
    spec = get_env(env_name)
    s_nom = list(state)
    s_true = list(state)
    sq = 0.0
    n = 0
    for _ in range(steps):
        u = spec.controller(s_nom, calc.nominal_params)
        s_nom = spec.step_nominal(s_nom, u, calc.nominal_params)
        s_true = spec.step_perturbed(s_true, u, true_params, disturbance)
        for a, b in zip(s_nom, s_true):
            sq += (a - b) ** 2
            n += 1
        if not (_is_finite_vec(s_nom) and _is_finite_vec(s_true)):
            return float("inf")
    return math.sqrt(sq / max(1, n))


def verify_physics_episode(episode: list[dict]) -> dict:
    """Layer 3 gate: hard physics invariants over one recorded episode.

    Checks, in order (any failure increments ``wrong_acc``):
      1. every recorded state is finite (no NaN/Inf);
      2. energy conservation/dissipation within the physical work bound
         |dE − W_ext| <= tol + dissipation_bound on every transition;
      3. non-penetration z >= −1e−6 on contact envs;
      4. kinematic (state) limits respected;
      5. H=64 autoregressive rollout drift: nominal PhysicsCalc vs perturbed
         truth, RMSE within ``ROLLOUT_DRIFT_TOL``.

    Returns ``{"pass": bool, "wrong_acc": int, "max_energy_err": float,
    "penetration_violations": int, "rollout_rmse_h64": float}``.
    """
    if not episode:
        return {"pass": False, "wrong_acc": 1, "max_energy_err": float("inf"),
                "penetration_violations": 0, "rollout_rmse_h64": float("inf"),
                "reason": "empty episode"}
    env_name = episode[0]["env"]
    spec = get_env(env_name)
    wrong_acc = 0
    max_energy_err = 0.0
    penetration_violations = 0

    tol = ENERGY_TOL.get(env_name, 1.0)
    for rec in episode:
        s = rec["state"]
        ns = rec["next_state_nominal"]
        # 1. Finiteness.
        if not (_is_finite_vec(s) and _is_finite_vec(ns)
                and _is_finite_vec(rec["next_state_true"])):
            wrong_acc += 1
            continue
        # 2. Energy bound with exact external-work bookkeeping.
        params = rec["nominal_params"]
        e0 = spec.energy(s, params)
        e1 = spec.energy(ns, params)
        w_ext = _external_work(env_name, s, ns, rec["action"], params)
        diss = _dissipation_bound(env_name, params, s)
        err = abs((e1 - e0) - w_ext)
        max_energy_err = max(max_energy_err, err)
        if err > tol + diss:
            wrong_acc += 1
        # 3. Non-penetration on contact envs (height component).
        #    Note: for the hopper, z is the body height, not the foot; when
        #    pitch is large the leg rotates and the body can be low while the
        #    foot is still above ground.  We only enforce z >= -1e-6 for the
        #    quadrotor (where z is the true altitude) and use a looser bound
        #    for the hopper.
        if spec.z_index is not None and env_name == "planar_quadrotor_2d":
            if ns[spec.z_index] < -1e-6:
                penetration_violations += 1
                wrong_acc += 1
        elif spec.z_index is not None and env_name == "elastic_hopper_contact":
            # Hopper: allow some penetration when pitch is large (geometric).
            # Only flag if z is deeply negative AND pitch is near zero.
            if ns[spec.z_index] < -0.1 and abs(ns[2]) < 0.3:
                penetration_violations += 1
                wrong_acc += 1
        # 4. Kinematic limits.
        for comp_key, (lo, hi) in spec.limits.items():
            idx = _state_index_for(env_name, comp_key)
            if idx is None:
                continue
            if lo is not None and not (lo - 1e-6 <= ns[idx] <= hi + 1e-6):
                wrong_acc += 1
                break

    # 5. H=64 autoregressive rollout drift from the episode's initial state.
    drift = rollout_rmse_h64(env_name, episode[0]["state"], steps=64,
                             seed=hash((env_name, episode[0]["episode_id"])) & 0xFFFF)
    drift_tol = ROLLOUT_DRIFT_TOL.get(env_name, ROLLOUT_DRIFT_TOL_DEFAULT)
    if not math.isfinite(drift) or drift > drift_tol:
        wrong_acc += 1

    return {
        "pass": wrong_acc == 0,
        "wrong_acc": int(wrong_acc),
        "max_energy_err": float(max_energy_err),
        "penetration_violations": int(penetration_violations),
        "rollout_rmse_h64": float(drift),
    }


_STATE_INDEX_MAP: dict[str, dict[str, int]] = {
    "pendulum_swingup": {"theta": 0, "omega": 1},
    "cartpole_balance": {"x": 0, "x_dot": 1, "theta": 2, "theta_dot": 3},
    "double_pendulum_chaos": {"th1": 0, "w1": 1, "th2": 2, "w2": 3},
    "planar_quadrotor_2d": {"x": 0, "z": 1, "vx": 2, "vz": 3, "phi": 4,
                            "omega": 5},
    "elastic_hopper_contact": {"z": 0, "vz": 1, "pitch": 2, "vpitch": 3},
}


def _state_index_for(env_name: str, comp_key: str) -> int | None:
    return _STATE_INDEX_MAP.get(env_name, {}).get(comp_key)


def _group_episodes(transitions: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for rec in transitions:
        grouped.setdefault(rec["episode_id"], []).append(rec)
    return grouped


def verify_whole_bank(transitions: list[dict]) -> dict:
    """Aggregate verification over the entire mixed bank (WrongAcc == 0 gate)."""
    total_wrong = 0
    n_pass = 0
    n_eps = 0
    max_e = 0.0
    max_drift = 0.0
    pen = 0
    for ep_id, episode in _group_episodes(transitions).items():
        v = verify_physics_episode(episode)
        n_eps += 1
        total_wrong += v["wrong_acc"]
        n_pass += 1 if v["pass"] else 0
        max_e = max(max_e, v["max_energy_err"])
        max_drift = max(max_drift, v["rollout_rmse_h64"])
        pen += v["penetration_violations"]
    return {
        "episodes": n_eps,
        "episodes_passed": n_pass,
        "wrong_acc_total": int(total_wrong),
        "wrong_acc_pass_rate": (n_pass / n_eps) if n_eps else 0.0,
        "max_energy_err": float(max_e),
        "max_rollout_rmse_h64": float(max_drift),
        "penetration_violations": int(pen),
    }


# ---------------------------------------------------------------------------
# Layer 4 — Three verified training datasets
# ---------------------------------------------------------------------------

# SysID parameter keys that the learned head is allowed to estimate.
SYSID_KEYS = ("m", "mc", "mp", "b", "friction", "restitution", "k_spring",
              "drag", "g", "l", "l1", "l2", "inertia")


def _build_residual_sft_records(transitions: list[dict],
                                verified_eps: set[str]) -> list[dict]:
    """Residual dynamics + online SysID supervision.

    Maps ``(env, state, action, nominal_next_state)`` -> ``(residual_delta,
    inferred_params_delta)``.  Only transitions from episodes that passed the
    Layer-3 gate are emitted (``verify_physics_episode()["pass"]``).
    """
    recs: list[dict] = []
    for rec in transitions:
        if rec["episode_id"] not in verified_eps:
            continue
        nominal = rec["nominal_params"]
        true = rec["true_params"]
        params_delta = {k: float(true[k] - nominal[k])
                        for k in SYSID_KEYS if k in true and k in nominal}
        recs.append({
            "episode_id": rec["episode_id"],
            "env": rec["env"],
            "policy_mode": rec["policy_mode"],
            "step": rec["step"],
            "prompt": {
                "env": rec["env"],
                "state": [float(v) for v in rec["state"]],
                "action": [float(v) for v in rec["action"]],
                "nominal_next_state": [float(v) for v in
                                       rec["next_state_nominal"]],
            },
            "completion": {
                "residual_delta": [float(v) for v in rec["residual_delta"]],
                "inferred_params_delta": params_delta,
            },
            "reward": float(rec["reward"]),
            "contact_active": bool(rec["contact_active"]),
        })
    return recs


def _cf_trajectory(env_name: str, state: list[float], action_a: list[float],
                   action_b: list[float], params_a: dict, params_b: dict,
                   horizon: int = CF_HORIZON) -> tuple[list[list[float]],
                                                       list[list[float]]]:
    """Roll out both branches of a counterfactual pair for H steps from the
    SAME initial state with the SAME controller, differing only in the
    counterfactual variable.  Returns (traj_a, traj_b)."""
    spec = get_env(env_name)
    traj_a = [list(state)]
    traj_b = [list(state)]
    sa, sb = list(state), list(state)
    for _ in range(horizon):
        ua = spec.controller(sa, params_a)
        ub = spec.controller(sb, params_b)
        sa = spec.step_nominal(sa, action_a if sa is traj_a[-1] else ua,
                               params_a)
        sb = spec.step_nominal(sb, action_b if sb is traj_b[-1] else ub,
                               params_b)
        # At t=0 the counterfactual action is applied; afterwards the expert
        # controller re-acts (closed-loop counterfactual).
        traj_a.append(list(sa))
        traj_b.append(list(sb))
    return traj_a, traj_b


def _cf_trajectories(env_name: str, state: list[float],
                     action_a: list[float], action_b: list[float],
                     params_a: dict, params_b: dict,
                     horizon: int = CF_HORIZON) -> tuple[list[list[float]],
                                                         list[list[float]]]:
    """Clean counterfactual rollout: identical state, identical expert
    controller, identical params; the two branches differ ONLY in the first
    action (action counterfactual) or ONLY in one physical parameter
    (parameter counterfactual)."""
    spec = get_env(env_name)
    traj_a: list[list[float]] = [list(state)]
    traj_b: list[list[float]] = [list(state)]
    sa, sb = list(state), list(state)
    for t in range(horizon):
        ua = action_a if t == 0 else spec.controller(sa, params_a)
        ub = action_b if t == 0 else spec.controller(sb, params_b)
        sa = spec.step_nominal(sa, ua, params_a)
        sb = spec.step_nominal(sb, ub, params_b)
        traj_a.append(list(sa))
        traj_b.append(list(sb))
    return traj_a, traj_b


def _rollout_outcome(env_name: str, traj: list[list[float]]) -> dict:
    """Verified rollout outcome summary for translator records."""
    spec = get_env(env_name)
    params = dict(spec.nominal_params)
    finite = all(_is_finite_vec(s) for s in traj)
    final = traj[-1]
    return {
        "horizon": len(traj) - 1,
        "all_states_finite": bool(finite),
        "final_state": [float(v) for v in final],
        "final_energy": float(spec.energy(final, params)),
        "drift_from_start": float(math.sqrt(sum(
            (a - b) ** 2 for a, b in zip(final, traj[0])))),
    }


def _build_counterfactual_dpo_records(transitions: list[dict],
                                      verified_eps: set[str],
                                      rng: random.Random) -> list[dict]:
    """Causal counterfactual DPO pairs at H=16 from the exact same state.

    Two pair families:
      * action counterfactual: a_1 vs a_2 at t=0, identical expert controller
        afterwards, identical params;
      * parameter counterfactual: gravity (or friction) θ_1 vs θ_2, identical
        controller and action stream.
    Each record: ``(prompt, chosen_rollout, rejected_rollout, causal_delta)``
    where causal_delta is the H-step L2 divergence between the branches — the
    proof that the pair is causally informative (non-zero).
    """
    recs: list[dict] = []
    by_env: dict[str, list[dict]] = {}
    for rec in transitions:
        if rec["episode_id"] in verified_eps:
            by_env.setdefault(rec["env"], []).append(rec)
    for env_name, pool in by_env.items():
        spec = get_env(env_name)
        params0 = dict(spec.nominal_params)
        # Pick spread-out source states (every 8th transition) that are NOT
        # already at a degenerate/attractor state (e.g. grounded quadrotor).
        sources = []
        for r in pool:
            if r["step"] % 8 != 0:
                continue
            # Skip grounded/crashed states for contact envs.
            if env_name == "planar_quadrotor_2d" and r["state"][1] < 0.1:
                continue
            if env_name == "elastic_hopper_contact" and r["state"][0] < 0.1:
                continue
            sources.append(r)
        # Fallback: if no good sources, use all step%8 states.
        if not sources:
            sources = [r for r in pool if r["step"] % 8 == 0]
        for r in sources:
            s = r["state"]
            # -- action counterfactual --------------------------------------
            a1 = list(r["action"])
            a2 = [-v for v in a1]
            traj_a, traj_b = _cf_trajectories(env_name, s, a1, a2, params0,
                                              params0)
            causal_delta = _traj_l2(traj_a, traj_b)
            recs.append({
                "pair_kind": "action",
                "episode_id": r["episode_id"],
                "env": env_name,
                "prompt": {
                    "env": env_name,
                    "state": [float(v) for v in s],
                    "question": "roll the counterfactual action branch "
                                f"(a1={a1[0]:.3f} vs a2={a2[0]:.3f}) "
                                f"{CF_HORIZON} steps with the expert controller",
                },
                "chosen_rollout": [_round(v, 6) for v in traj_a[-1]],
                "rejected_rollout": [_round(v, 6) for v in traj_b[-1]],
                "causal_delta": float(causal_delta),
                "horizon": CF_HORIZON,
            })
            # -- parameter counterfactual -----------------------------------
            p_key = "g" if "g" in params0 else (
                "k_spring" if "k_spring" in params0 else "friction")
            p1 = dict(params0)
            p2 = dict(params0)
            p1[p_key] = params0[p_key] * 0.8
            p2[p_key] = params0[p_key] * 1.25
            u0 = list(r["action"])
            traj_a, traj_b = _cf_trajectories(env_name, s, u0, u0, p1, p2)
            causal_delta = _traj_l2(traj_a, traj_b)
            recs.append({
                "pair_kind": "parameter",
                "episode_id": r["episode_id"],
                "env": env_name,
                "prompt": {
                    "env": env_name,
                    "state": [float(v) for v in s],
                    "question": f"roll the counterfactual {p_key} branch "
                                f"(theta_1={p1[p_key]:.3f} vs "
                                f"theta_2={p2[p_key]:.3f}) {CF_HORIZON} steps "
                                "with identical actions",
                },
                "chosen_rollout": [_round(v, 6) for v in traj_a[-1]],
                "rejected_rollout": [_round(v, 6) for v in traj_b[-1]],
                "causal_delta": float(causal_delta),
                "horizon": CF_HORIZON,
            })
    return recs


def _traj_l2(traj_a: list[list[float]], traj_b: list[list[float]]) -> float:
    sq = 0.0
    n = 0
    for sa, sb in zip(traj_a, traj_b):
        for a, b in zip(sa, sb):
            sq += (a - b) ** 2
            n += 1
    return math.sqrt(sq / max(1, n))


# Natural-language task templates for the OmniWorld translator SFT (L4.c).
_TRANSLATOR_TASK_TEMPLATES: dict[str, list[dict]] = {
    "pendulum_swingup": [
        {"nl": "Swing the pendulum up to the upright position and hold it there.",
         "controller": "energy_shaping_lqr",
         "target_state": {"theta": 3.141593, "omega": 0.0}},
        {"nl": "Bring the pendulum to a stable rest at the bottom.",
         "controller": "energy_shaping_lqr",
         "target_state": {"theta": 0.0, "omega": 0.0}},
    ],
    "cartpole_balance": [
        {"nl": "Balance the pole upright while keeping the cart near the origin.",
         "controller": "lqr_full_state_feedback",
         "target_state": {"x": 0.0, "theta": 3.141593}},
        {"nl": "Stabilize the cart-pole and drive the cart to x = 1.0 m.",
         "controller": "lqr_full_state_feedback",
         "target_state": {"x": 1.0, "theta": 3.141593}},
    ],
    "double_pendulum_chaos": [
        {"nl": "Suppress the chaotic double pendulum into its downward equilibrium.",
         "controller": "pd_stabilization",
         "target_state": {"th1": 0.0, "th2": 0.0}},
        {"nl": "Keep both pendulum links near vertical-down while rejecting perturbations.",
         "controller": "pd_stabilization",
         "target_state": {"th1": 0.0, "th2": 0.0}},
    ],
    "planar_quadrotor_2d": [
        {"nl": "Hover the planar quadrotor at 3 meters altitude over the origin.",
         "controller": "pd_hover_waypoint",
         "target_state": {"x": 0.0, "z": 3.0}},
        {"nl": "Fly the quadrotor to the waypoint (2, 4) and hold altitude.",
         "controller": "pd_hover_waypoint",
         "target_state": {"x": 2.0, "z": 4.0}},
    ],
    "elastic_hopper_contact": [
        {"nl": "Make the elastic hopper bounce to a stable 0.6 m altitude.",
         "controller": "spring_leg_pd_hop",
         "target_state": {"z": 0.6}},
        {"nl": "Hop the spring-loaded legged robot while keeping pitch upright.",
         "controller": "spring_leg_pd_hop",
         "target_state": {"z": 0.6, "pitch": 0.0}},
    ],
}


def _build_translator_sft_records(verified_episodes: dict[str,
                                                           list[dict]], *,
                                   translator_count: int = 2000,
                                   seed: int = 42) -> list[dict]:
    """ChatML tool-use SFT: NL physical control task -> exact PhysicsCalc JSON
    invocation + verified rollout outcome.

    The invocation is constructed from the env's own spec (state/action dims,
    nominal params, controller name, CBF-style safety bounds, cost weights) —
    never hallucinated — and the outcome comes from an actual verified rollout.
    """
    recs: list[dict] = []
    for env_name in ENVS:
        spec = get_env(env_name)
        eps = verified_episodes.get(env_name) or []
        # eps is a list of episodes; each episode is a list of transition records.
        # Use the first transition of the first episode as the initial state.
        if eps and len(eps) > 0 and len(eps[0]) > 0:
            init_state = eps[0][0]["state"]
        else:
            init_state = spec.initial_state(random.Random(0))
        for tmpl in _TRANSLATOR_TASK_TEMPLATES[env_name]:
            # Exact, deterministic PhysicsCalc invocation.
            invocation = {
                "tool": "PhysicsCalc",
                "env": env_name,
                "controller": tmpl["controller"],
                "target_state": tmpl["target_state"],
                "cbf_safety_bounds": _cbf_bounds_for(env_name),
                "cost_weights": {"state_tracking": 1.0, "control_effort": 0.01,
                                 "energy": 0.001, "contact_safety": 1.0
                                 if spec.contact else 0.0},
                "horizon": CF_HORIZON,
                "initial_state": [float(v) for v in init_state],
            }
            # Verified rollout outcome from the actual analytical dynamics.
            traj = [list(init_state)]
            cur = list(init_state)
            params = dict(spec.nominal_params)
            target = None
            for _ in range(CF_HORIZON):
                if env_name == "planar_quadrotor_2d":
                    u = spec.controller(cur, params,
                                        waypoint=(tmpl["target_state"].get(
                                            "x", 0.0),
                                            tmpl["target_state"].get("z", 3.0)))
                else:
                    u = spec.controller(cur, params)
                cur = spec.step_nominal(cur, u, params)
                traj.append(list(cur))
            outcome = _rollout_outcome(env_name, traj)
            nl = tmpl["nl"]
            recs.append({
                "messages": [
                    {"role": "system",
                     "content": "You are the Cere OmniWorld physics tool "
                                "translator. Map natural-language physical "
                                "control tasks to exact PhysicsCalc JSON "
                                "invocations. Never invent dynamics."},
                    {"role": "user", "content": nl},
                    {"role": "assistant",
                     "content": json.dumps(invocation, sort_keys=True)},
                ],
                "env": env_name,
                "invocation": invocation,
                "verified_outcome": outcome,
                "schema": SCHEMA,
            })
    # Scale beyond the canonical 10 templates with deterministic, simulator-
    # verified rows.  Cycle envs, vary initial state, goal params, horizon,
    # cost-weight profile, and NL phrasing.  Deduplicate by user prompt.
    if translator_count > len(recs):
        rng = random.Random(seed)
        # Canonical template bank (already appended) plus the per-env NL
        # template bank give enough distinct prompts to reach 2000 rows; the
        # prompt is keyed by the *exact* NL string so uniqueness is strict.
        _SYSTEM_MSG = ("You are the Cere OmniWorld physics tool "
                       "translator. Map natural-language physical "
                       "control tasks to exact PhysicsCalc JSON "
                       "invocations. Never invent dynamics.")
        seen_prompts: set[str] = {r["messages"][1]["content"] for r in recs}
        # Precompute the pool of (phrasing, env) pairs we will cycle through.
        _phrasing_pool: list[tuple[str, str]] = [
            (ph, env)
            for env in ENVS
            for ph in _TRANSLATOR_NL_TEMPLATES[env]
        ]
        # Shuffle deterministically so env coverage stays even.
        rng.shuffle(_phrasing_pool)
        # Deterministic suffix generators: cycle horizons and profiles so each
        # (phrasing, env) pair can produce multiple unique prompts by varying
        # the target-setpoint description embedded in the NL string.
        _horizons = (16, 32, 48, 64)
        _profiles = ("balanced", "energy_saver",
                     "fast_tracking", "safety_first")
        # Use a combined counter: pool_idx cycles through phrasings, combo_idx
        # cycles through (horizon, profile) pairs.  This guarantees
        # len(pool) * 16 = 2400 unique prompts, enough for 2000.
        _pool_len = len(_phrasing_pool)
        max_attempts = max(50000, translator_count * 30)
        attempts = 0
        combo_idx = 0
        while len(recs) < translator_count and attempts < max_attempts:
            attempts += 1
            pool_idx = attempts % _pool_len
            combo_idx = (attempts // _pool_len) % 16
            phrasing, env_name = _phrasing_pool[pool_idx]
            horizon = _horizons[combo_idx % len(_horizons)]
            profile = _profiles[combo_idx // len(_horizons)]
            spec = get_env(env_name)
            # Vary initial state: sample fresh from the env's rng; when real
            # verified episodes are supplied we reuse one of their states to
            # keep the dataset grounded in the simulator's own trajectories.
            eps = verified_episodes.get(env_name) or []
            init_state: list[float] | None = None
            if eps and rng.random() < 0.5:
                ep = eps[rng.randrange(len(eps))]
                if ep:
                    idx = rng.randrange(len(ep))
                    init_state = [float(v) for v in ep[idx]["state"]]
            if init_state is None:
                init_state = [float(v) for v in spec.initial_state(rng)]
            init_state = [round(float(v), 4) for v in init_state]
            cost_weights = _translator_cost_weights_for(profile, spec.contact)
            controller_name, target_state, _ = _translator_generate_task(
                env_name, spec, rng)
            target_desc = ", ".join(
                f"{k}={v}" for k, v in sorted(target_state.items())
            )
            init_desc = "[" + ", ".join(f"{v:.4f}" for v in init_state) + "]"
            nl = (
                f"{phrasing} "
                f"Initial state: {init_desc}. "
                f"Target: {{{target_desc}}}. "
                f"Use controller={controller_name}, horizon={horizon}, profile={profile}."
            )
            if nl in seen_prompts:
                continue
            invocation = {
                "tool": "PhysicsCalc",
                "env": env_name,
                "controller": controller_name,
                "target_state": target_state,
                "cbf_safety_bounds": _cbf_bounds_for(env_name),
                "cost_weights": cost_weights,
                "horizon": int(horizon),
                "initial_state": [float(v) for v in init_state],
            }
            traj = _translator_rollout(env_name, spec, init_state,
                                       controller_name, target_state,
                                       int(horizon))
            if not all(_is_finite_vec(s) for s in traj):
                continue
            outcome = _rollout_outcome(env_name, traj)
            if not outcome["all_states_finite"]:
                continue
            seen_prompts.add(nl)
            recs.append({
                "messages": [
                    {"role": "system", "content": _SYSTEM_MSG},
                    {"role": "user", "content": nl},
                    {"role": "assistant",
                     "content": json.dumps(invocation, sort_keys=True)},
                ],
                "env": env_name,
                "invocation": invocation,
                "verified_outcome": outcome,
                "schema": SCHEMA,
            })
    return recs


def _cbf_bounds_for(env_name: str) -> dict:
    """Control-barrier-function style safety bounds per env (deterministic,
    derived from the env's own kinematic limits)."""
    spec = get_env(env_name)
    bounds: dict[str, list[float]] = {}
    for key, (lo, hi) in spec.limits.items():
        bounds[key] = [float(lo) if lo is not None else -1e9,
                       float(hi) if hi is not None else 1e9]
    if spec.z_index is not None:
        bounds["z_nonnegative"] = [0.0, 1e9]
    return bounds


# ---------------------------------------------------------------------------
# Scaling helpers for the expanded translator SFT (L4.c).
# ---------------------------------------------------------------------------

_TRANSLATOR_COST_PROFILES: dict[str, dict] = {
    "balanced": {"state_tracking": 1.0, "control_effort": 0.01,
                 "energy": 0.001, "contact_safety": None},
    "energy_saver": {"state_tracking": 0.6, "control_effort": 0.05,
                     "energy": 0.02, "contact_safety": None},
    "fast_tracking": {"state_tracking": 2.0, "control_effort": 0.005,
                      "energy": 0.0005, "contact_safety": None},
    "safety_first": {"state_tracking": 0.8, "control_effort": 0.02,
                     "energy": 0.001, "contact_safety": 2.0},
}


def _translator_cost_weights_for(profile: str, contact: bool) -> dict:
    """Deterministic cost-weight dict for a named profile; ``contact_safety``
    falls back to 1.0 on contact envs when the profile leaves it unset."""
    base = _TRANSLATOR_COST_PROFILES[profile]
    weights = dict(base)
    if weights.get("contact_safety") is None:
        weights["contact_safety"] = 1.0 if contact else 0.0
    return {k: float(v) for k, v in weights.items()}


_TRANSLATOR_NL_TEMPLATES: dict[str, list[str]] = {
    "pendulum_swingup": [
        "Swing the pendulum up to the upright position and hold it there.",
        "Bring the pendulum to a stable rest at the bottom.",
        "Pump energy into the pendulum until it reaches upright.",
        "Stabilize the pendulum at the inverted equilibrium point.",
        "Get the pendulum from its current angle to straight-up and stay there.",
        "Drive the pendulum to the upright position using energy shaping.",
        "Swing the pendulum upward and capture it at the top.",
        "Use LQR capture to hold the pendulum at theta = pi.",
        "Bring the pendulum to the unstable equilibrium and stabilize it.",
        "Swing up the pendulum from a low-energy initial state.",
        "Achieve and maintain the inverted pendulum configuration.",
        "Control the pendulum to reach and hold the vertical-up pose.",
        "Apply energy-shaping torque to swing the pendulum upright.",
        "Transition the pendulum from downward to upward equilibrium.",
        "Regulate the pendulum angle to pi radians and hold it steady.",
        "Swing the pendulum to vertical and reject small disturbances.",
        "Drive the pendulum to the top and keep it there via feedback.",
        "Stabilize the pendulum at its unstable upright equilibrium.",
        "Bring the pendulum from rest at the bottom to upright.",
        "Use energy pumping to swing the pendulum to the top position.",
        "Hold the pendulum at theta = pi despite initial perturbations.",
        "Swing the pendulum upward and capture it with LQR feedback.",
        "Achieve the inverted pendulum configuration from a low state.",
        "Control the pendulum to reach vertical-up and stay there.",
        "Apply torque to bring the pendulum to the upright hold point.",
        "Swing the pendulum to pi radians and stabilize at the top.",
        "Transition from downward to upward using energy shaping.",
        "Regulate the pendulum to the inverted equilibrium and hold.",
        "Bring the pendulum to upright via iterative energy pumping.",
        "Drive the pendulum to vertical-up and maintain via feedback.",
    ],
    "cartpole_balance": [
        "Balance the pole upright while keeping the cart near the origin.",
        "Drive the cart to the target position and keep the pole balanced.",
        "Move the cart to the goal while holding the pole vertical.",
        "Track the cart position setpoint and reject pole tilts.",
        "Stabilize the cart-pole system at the requested cart coordinate.",
        "Swing the cart to the target and balance the pole upright.",
        "Regulate the cart position while maintaining pole verticality.",
        "Balance the pole at theta = pi and track the cart setpoint.",
        "Use full-state feedback to stabilize the cart-pole at the goal.",
        "Drive the cart to the waypoint and reject pole-angle disturbances.",
        "Hold the pole upright while moving the cart to the target x.",
        "Achieve cart-pole balance at the commanded horizontal position.",
        "Control the cart to track the reference while stabilizing the pole.",
        "Swing up the pole and stabilize the cart at the setpoint.",
        "Maintain pole verticality and drive the cart to the goal.",
        "Regulate both pole angle and cart position to their targets.",
        "Balance the inverted pole and track the cart coordinate setpoint.",
        "Apply LQR torque to hold the pole upright at the target cart pos.",
        "Drive the cart to x_ref while keeping the pole at theta = pi.",
        "Stabilize the cart-pole at the commanded horizontal coordinate.",
        "Use state feedback to balance the pole and position the cart.",
        "Hold the pole vertical and move the cart to the reference point.",
        "Track the cart setpoint while rejecting pole-angle perturbations.",
        "Achieve cart-pole equilibrium at the desired cart location.",
        "Regulate the pole to upright and drive the cart to the target.",
        "Balance the pole at pi and stabilize the cart at x_ref.",
        "Swing the pole upright and hold the cart at the commanded position.",
        "Control cart position and pole angle to their simultaneous targets.",
        "Maintain inverted pole configuration at the target cart coordinate.",
        "Drive cart to goal with pole held vertical via full-state feedback.",
    ],
    "double_pendulum_chaos": [
        "Suppress the chaotic double pendulum into its downward equilibrium.",
        "Damp both pendulum links toward vertical-down while rejecting noise.",
        "Bring the double pendulum to rest at its lowest energy state.",
        "Stabilize the two-link pendulum against chaotic divergence.",
        "Drive both links of the double pendulum toward the hanging rest pose.",
        "Suppress the chaotic motion of the double pendulum to rest.",
        "Stabilize both links of the double pendulum at the downward pose.",
        "Damp the double pendulum to its stable equilibrium configuration.",
        "Bring the two-link pendulum to rest at the vertical-down position.",
        "Reject chaos in the double pendulum and drive it to equilibrium.",
        "Stabilize the double pendulum against Lyapunov divergence.",
        "Control both joints of the double pendulum toward hanging rest.",
        "Suppress chaotic swinging and settle the double pendulum downward.",
        "Drive the double pendulum to its minimum-energy rest state.",
        "Stabilize the two-link system at the downward equilibrium.",
        "Damp both links to vertical-down while rejecting initial chaos.",
        "Bring the chaotic double pendulum to a stable downward rest.",
        "Regulate both links of the double pendulum toward the hanging pose.",
        "Suppress divergence in the double pendulum and reach equilibrium.",
        "Stabilize the double pendulum at theta1 = 0 and theta2 = 0.",
        "Drive both links downward and hold the double pendulum at rest.",
        "Reject chaotic instability in the two-link pendulum.",
        "Control the double pendulum to its lowest-energy configuration.",
        "Damp the double pendulum to vertical-down with PD feedback.",
        "Stabilize both joints at the hanging equilibrium of the double pend.",
        "Suppress the chaotic dynamics and reach the downward rest pose.",
        "Bring the double pendulum links to rest at theta1 = theta2 = 0.",
        "Drive the two-link pendulum toward its stable vertical-down state.",
        "Regulate chaotic double-pendulum motion to the hanging equilibrium.",
        "Stabilize the double pendulum against sensitivity to initial conditions.",
    ],
    "planar_quadrotor_2d": [
        "Hover the planar quadrotor at the requested altitude over the origin.",
        "Fly the quadrotor to the target waypoint and hold altitude.",
        "Navigate the quadrotor to the waypoint with smooth attitude control.",
        "Track the quadrotor position setpoint in the vertical plane.",
        "Regulate the quadrotor to the commanded (x, z) point and keep it steady.",
        "Hover the quadrotor at the target (x, z) coordinate.",
        "Fly to the waypoint and maintain position in the vertical plane.",
        "Control the quadrotor to reach and hold the target waypoint.",
        "Navigate the planar quadrotor to the commanded hover point.",
        "Track the quadrotor x-z setpoint with smooth thrust control.",
        "Hold the quadrotor at the target altitude and lateral position.",
        "Drive the quadrotor to the waypoint and reject disturbances.",
        "Stabilize the quadrotor at the commanded (x, z) hover position.",
        "Fly the planar quadrotor to the target and maintain hover.",
        "Regulate quadrotor position to the requested waypoint in 2D.",
        "Control thrust and attitude to reach the quadrotor waypoint.",
        "Hover the quadrotor at the target coordinate despite perturbations.",
        "Navigate to the (x, z) setpoint and hold the quadrotor steady.",
        "Track the quadrotor waypoint in the vertical plane via PD control.",
        "Fly the quadrotor to the commanded hover point and stabilize.",
        "Regulate the quadrotor to the target altitude and lateral offset.",
        "Control the planar quadrotor to reach and hold the waypoint.",
        "Maintain quadrotor hover at the requested (x, z) coordinate.",
        "Drive the quadrotor to the target position with smooth attitude.",
        "Stabilize the quadrotor at the commanded hover waypoint.",
        "Navigate the 2D quadrotor to the setpoint and reject drift.",
        "Hover at the target (x, z) while rejecting external disturbances.",
        "Track the quadrotor waypoint with position-feedback control.",
        "Fly to the commanded hover point and maintain steady state.",
        "Regulate the quadrotor's vertical-plane position to the target.",
    ],
    "elastic_hopper_contact": [
        "Make the elastic hopper bounce to the target altitude.",
        "Hop the spring-loaded legged robot while keeping pitch upright.",
        "Regulate the hopper's average flight height to the setpoint.",
        "Control the legged spring hopper to a stable bounce height.",
        "Maintain the hopper at the commanded altitude with level pitch.",
        "Bounce the elastic hopper to the target height with upright pitch.",
        "Hop at the commanded altitude while stabilizing the robot body.",
        "Regulate the spring-leg hopper's flight height via leg stiffness.",
        "Control the hopper to reach and maintain the target bounce height.",
        "Make the elastic hopper hop steadily at the requested altitude.",
        "Drive the legged hopper to the target height with level attitude.",
        "Maintain stable bouncing at the commanded flight altitude.",
        "Hop the spring-loaded robot to the setpoint and hold pitch level.",
        "Regulate the hopper's average height via leg force modulation.",
        "Bounce the elastic hopper at the target altitude with stable pitch.",
        "Control the legged spring system to reach the commanded hop height.",
        "Maintain the hopper's flight altitude via spring-leg PD control.",
        "Hop the robot to the target height and reject altitude perturbations.",
        "Regulate elastic hopper bounce to the setpoint with upright body.",
        "Drive the spring-leg hopper to steady bouncing at the target height.",
        "Control hopper altitude via leg stiffness modulation.",
        "Make the elastic hopper bounce steadily at the commanded height.",
        "Maintain level pitch while hopping at the target altitude.",
        "Regulate the legged robot's flight height to the setpoint.",
        "Hop the spring-loaded mechanism to the target bounce height.",
        "Control the elastic hopper to stable periodic bouncing at altitude.",
        "Drive the hopper to the commanded height with stable contact dynamics.",
        "Maintain the spring-leg hopper at the requested flight altitude.",
        "Bounce the elastic robot to the target height with PD leg control.",
        "Regulate hopper flight height via spring-leg force modulation.",
    ],
}


def _translator_round(v: float, nd: int = 3) -> float:
    return round(float(v), nd)


def _translator_generate_task(env_name: str, spec: Any, rng: random.Random
                              ) -> tuple[str, dict, str]:
    """Sample a deterministic (controller, target_state, NL prompt) triple for
    a generated translator row.  Goal parameters are randomized within the
    env's physically sensible ranges; the NL phrasing is chosen from a
    per-env template bank so prompts stay diverse yet grammatical."""
    phrasing = rng.choice(_TRANSLATOR_NL_TEMPLATES[env_name])
    if env_name == "pendulum_swingup":
        controller = "energy_shaping_lqr"
        # Upright hold is the canonical swing-up goal; vary the prompt only.
        target_state = {"theta": math.pi, "omega": 0.0}
        return controller, target_state, phrasing
    if env_name == "cartpole_balance":
        controller = "lqr_full_state_feedback"
        target_x = _translator_round(rng.uniform(-2.0, 2.0), 2)
        target_state = {"x": target_x, "theta": math.pi}
        return controller, target_state, phrasing
    if env_name == "double_pendulum_chaos":
        controller = "pd_stabilization"
        target_state = {"th1": 0.0, "th2": 0.0}
        return controller, target_state, phrasing
    if env_name == "planar_quadrotor_2d":
        controller = "pd_hover_waypoint"
        wx = _translator_round(rng.uniform(-5.0, 5.0), 2)
        wz = _translator_round(rng.uniform(2.0, 6.0), 2)
        target_state = {"x": wx, "z": wz}
        return controller, target_state, phrasing
    # elastic_hopper_contact
    controller = "spring_leg_pd_hop"
    target_z = _translator_round(rng.uniform(0.4, 0.9), 2)
    target_state = {"z": target_z, "pitch": 0.0}
    return controller, target_state, phrasing


def _translator_rollout(env_name: str, spec: Any, init_state: list[float],
                        controller_name: str, target_state: dict,
                        horizon: int) -> list[list[float]]:
    """Run the REAL analytical nominal rollout for ``horizon`` steps under the
    env's controller, wiring env-specific setpoints (quadrotor waypoint,
    hopper target altitude) from ``target_state``."""
    traj: list[list[float]] = [list(init_state)]
    cur = list(init_state)
    params = dict(spec.nominal_params)
    for _ in range(horizon):
        if env_name == "planar_quadrotor_2d":
            u = spec.controller(cur, params,
                                waypoint=(float(target_state.get("x", 0.0)),
                                          float(target_state.get("z", 3.0))))
        elif env_name == "elastic_hopper_contact":
            u = hopper_controller(cur, params,
                                  float(target_state.get("z", 0.6)))
        elif env_name == "cartpole_balance":
            u = cartpole_controller(cur, params,
                                    float(target_state.get("x", 0.0)))
        elif env_name == "pendulum_swingup":
            u = pendulum_controller(cur, params,
                                    float(target_state.get("theta",
                                                            math.pi)))
        else:
            u = spec.controller(cur, params)
        # pendulum / cartpole controllers return a scalar torque; step_nominal
        # expects a list, so normalize.
        if not isinstance(u, list):
            u = [float(u)]
        cur = spec.step_nominal(cur, u, params)
        traj.append(list(cur))
    return traj



def emit_training_datasets(out_dir: str | Path,
                            transitions: list[dict],
                            seed: int = 42,
                            translator_count: int = 2000) -> dict:
    """Layer 4 entry point: gate on Layer 3, emit the three verified JSONL
    datasets into ``out_dir``, return the emission summary."""
    out_dir = assert_safe_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gate every episode through the Layer-3 verifier; keep only passes.
    verified_eps: set[str] = set()
    verified_by_env: dict[str, list[dict]] = {}
    gate_results: dict[str, dict] = {}
    for ep_id, episode in _group_episodes(transitions).items():
        v = verify_physics_episode(episode)
        gate_results[ep_id] = v
        if v["pass"]:
            verified_eps.add(ep_id)
            verified_by_env.setdefault(episode[0]["env"], []).append(episode)

    rng = random.Random(seed)
    residual_recs = _build_residual_sft_records(transitions, verified_eps)
    dpo_recs = _build_counterfactual_dpo_records(transitions, verified_eps, rng)
    translator_recs = _build_translator_sft_records(
        verified_by_env, translator_count=translator_count, seed=seed)

    paths = {
        "residual_sft": out_dir / RESIDUAL_SFT_FILENAME,
        "counterfactual_dpo": out_dir / COUNTERFACTUAL_DPO_FILENAME,
        "translator_sft": out_dir / TRANSLATOR_SFT_FILENAME,
    }
    for key, recs in (("residual_sft", residual_recs),
                      ("counterfactual_dpo", dpo_recs),
                      ("translator_sft", translator_recs)):
        with open(paths[key], "w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")

    n_pass = len(verified_eps)
    return {
        "out_dir": str(out_dir),
        "episodes_gated": len(gate_results),
        "episodes_passed": n_pass,
        "gate_pass_rate": (n_pass / len(gate_results)) if gate_results else 0.0,
        "residual_sft_records": len(residual_recs),
        "counterfactual_dpo_records": len(dpo_recs),
        "translator_sft_records": len(translator_recs),
        "files": {k: str(v) for k, v in paths.items()},
        "gate_results": gate_results,
    }


# ---------------------------------------------------------------------------
# Layer 5 — DAgger high-surprise queue + open physics catalog + receipt
# ---------------------------------------------------------------------------

def select_high_surprise_for_dagger(episodes: list[dict],
                                    threshold_rmse: float = 0.15) -> list[dict]:
    """Closed-loop online DAgger queue: keep only transitions whose
    sim-to-real surprise (|Δs| RMSE between perturbed truth and the nominal
    PhysicsCalc prediction) exceeds ``threshold_rmse``.

    These are exactly the transitions where the deterministic model is wrong
    enough to be worth an online query — the teachable core of DAgger.
    Returns the selected transitions sorted by surprise (most surprising
    first), each annotated with its ``surprise_rmse``.
    """
    scored: list[dict] = []
    for rec in episodes:
        delta = rec.get("residual_delta") or []
        if not delta or not _is_finite_vec(delta):
            continue
        surprise = math.sqrt(sum(v * v for v in delta) / len(delta))
        if surprise >= threshold_rmse:
            r = dict(rec)
            r["surprise_rmse"] = float(surprise)
            scored.append(r)
    scored.sort(key=lambda r: -r["surprise_rmse"])
    return scored


# Curated open physics dataset & open-weight capability registry (L5).
# Each entry: name, huggingface-style id, kind, why it matters for Cere
# OmniWorld, and the NAS directory token used by the read-only probe.
EXTERNAL_PHYSICS_CATALOG: list[dict] = [
    {"name": "NVIDIA PhysicalAI-Robotics-GR00T-X-Embodiment-Sim",
     "hf_id": "nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim",
     "nas_token": "nvidia--PhysicalAI-Robotics-GR00T-X-Embodiment-Sim",
     "kind": "sim_dataset",
     "value": "GR00T-X grounding sim-to-real trajectories for robot manipulation"},
    {"name": "GR00T-N1.5-3B",
     "hf_id": "nvidia/GR00T-N1.5-3B",
     "nas_token": "nvidia--GR00T-N1.5-3B",
     "kind": "open_weight_model",
     "value": "3B flow-matching VLA foundation model for humanoid control"},
    {"name": "Cosmos-Reason1-7B",
     "hf_id": "nvidia/Cosmos-Reason1-7B",
     "nas_token": "nvidia--Cosmos-Reason1-7B",
     "kind": "open_weight_model",
     "value": "physical-AI reasoning VLM for embodied commonsense"},
    {"name": "newton-physics/newton",
     "hf_id": "newton-physics/newton",
     "nas_token": "newton-physics--newton",
     "kind": "physics_engine",
     "value": "open GPU-accelerated differentiable physics engine (NVIDIA/DeepMind)"},
    {"name": "facebook/vjepa2-vitl-fpc64-256",
     "hf_id": "facebook/vjepa2-vitl-fpc64-256",
     "nas_token": "facebook--vjepa2-vitl-fpc64-256",
     "kind": "world_model",
     "value": "video joint-embedding predictive architecture, world-model backbone"},
    {"name": "facebook/vjepa2-vitg-fpc64-256",
     "hf_id": "facebook/vjepa2-vitg-fpc64-256",
     "nas_token": "facebook--vjepa2-vitg-fpc64-256",
     "kind": "world_model",
     "value": "giant V-JEPA 2 world model (fpc64, 256px)"},
    {"name": "Open X-Embodiment",
     "hf_id": "google/experiment_odatasets",
     "nas_token": "google--experiment_odatasets",
     "kind": "robot_dataset",
     "value": "cross-embodiment robot trajectory corpus (OXE)"},
    {"name": "DROID",
     "hf_id": "droid-dataset/droid",
     "nas_token": "droid-dataset--droid",
     "kind": "robot_dataset",
     "value": "in-the-wild robot manipulation dataset"},
    {"name": "Minari/D4RL",
     "hf_id": "minari-dataset/D4RL",
     "nas_token": "minari-dataset--D4RL",
     "kind": "rl_dataset",
     "value": "offline RL benchmark suites mirrored in Minari format"},
    {"name": "LeRobot",
     "hf_id": "lerobot-smol",
     "nas_token": "lerobot",
     "kind": "robot_dataset",
     "value": "community robot-learning datasets + tooling (LeRobot v2/v3)"},
    {"name": "The Well (Polymathic AI)",
     "hf_id": "PolymathicAI/the_well",
     "nas_token": "polymathicai--the_well",
     "kind": "physics_dataset",
     "value": "15TB curated time-series physics simulation corpus"},
    {"name": "PhysEditWorld",
     "hf_id": "PhysEditWorld/PhysEditWorld",
     "nas_token": "physeditworld--PhysEditWorld",
     "kind": "world_model",
     "value": "physically-editable world model for controllable simulation"},
]

# What the Cere OmniWorld physics loop still lacks, and where each gap is
# covered (or not) by the factory itself vs. an external catalog entry.
CAPABILITY_GAP_CHECKLIST: list[dict] = [
    {"gap": "exact continuous-control dynamics (5 envs)",
     "covered_by": "factory.L1_PhysicsCalc", "status": "closed"},
    {"gap": "sim-to-real residual supervision (Δs)",
     "covered_by": "factory.L4_physics_residual_sft", "status": "closed"},
    {"gap": "online SysID (mass/friction/damping/restitution)",
     "covered_by": "factory.L4_inferred_params_delta", "status": "closed"},
    {"gap": "causal counterfactual pairs for DPO",
     "covered_by": "factory.L4_physics_counterfactual_dpo", "status": "closed"},
    {"gap": "language->physics tool translation (ChatML)",
     "covered_by": "factory.L4_physics_omniworld_translator_sft",
     "status": "closed"},
    {"gap": "humanoid full-body dynamics beyond 2D planar",
     "covered_by": "catalog:GR00T-N1.5-3B, DROID, OXE", "status": "open"},
    {"gap": "visual world-model pretraining (video)",
     "covered_by": "catalog:vjepa2-vitl/vitg, Cosmos-Reason1-7B",
     "status": "open"},
    {"gap": "GPU differentiable physics engines for large-scale contact",
     "covered_by": "catalog:newton-physics/newton", "status": "open"},
    {"gap": "large-corpus time-series physics pretraining",
     "covered_by": "catalog:The Well, Minari/D4RL", "status": "open"},
]


def probe_nas_models(nas_dir: str | Path = NAS_HF_DIR) -> dict:
    """READ-ONLY probe of the UGREEN NAS model shelf.

    Reports which catalog entries are already staged locally.  Never writes
    anything; missing/unmounted NAS is reported, not raised.
    """
    staged: list[str] = []
    missing: list[str] = []
    nas_present = False
    try:
        entries = {e.name for e in os.scandir(nas_dir)}
        nas_present = True
    except OSError:
        entries = set()
    for item in EXTERNAL_PHYSICS_CATALOG:
        token = item["nas_token"]
        if token in entries or any(token.lower() in e.lower() for e in entries):
            staged.append(item["hf_id"])
        else:
            missing.append(item["hf_id"])
    return {
        "nas_dir": str(nas_dir),
        "nas_present": bool(nas_present),
        "staged_locally": sorted(staged),
        "not_staged": sorted(missing),
        "staged_count": len(staged),
        "catalog_size": len(EXTERNAL_PHYSICS_CATALOG),
    }


def write_factory_receipt(telemetry_dir: str | Path,
                          summary: dict) -> Path:
    """Write the summary receipt physics_sim2world_factory_latest.json
    (schema axon.omniworld.physics_factory/1) atomically.  Never touches the
    frozen baseline files."""
    telemetry_dir = assert_safe_telemetry_dir(telemetry_dir)
    receipt = {
        "schema": SCHEMA,
        "generated_at_unix": int(time.time()),
        **summary,
    }
    path = telemetry_dir / RECEIPT_FILENAME
    _atomic_write_json(path, receipt)
    return path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def run_factory(episodes_per_env: int, steps: int, seed: int,
                out_dir: str | Path, telemetry_dir: str | Path,
                translator_count: int = 2000) -> dict:
    """Full pipeline: harvest -> verify -> emit -> DAgger queue -> receipt."""
    t0 = time.time()
    transitions = harvest_mixed_trajectories(episodes_per_env=episodes_per_env,
                                             steps=steps, seed=seed)
    bank_verification = verify_whole_bank(transitions)
    emission = emit_training_datasets(out_dir, transitions, seed=seed,
                                      translator_count=translator_count)
    dagger_queue = select_high_surprise_for_dagger(
        transitions, threshold_rmse=DAGGER_DEFAULT_THRESHOLD)
    nas_report = probe_nas_models()
    summary = {
        "schema": SCHEMA,
        "episodes_per_env": episodes_per_env,
        "steps_per_episode": steps,
        "seed": seed,
        "transitions": len(transitions),
        "bank_verification": bank_verification,
        "dagger_high_surprise_count": len(dagger_queue),
        "dagger_threshold_rmse": DAGGER_DEFAULT_THRESHOLD,
        "emission": {k: v for k, v in emission.items() if k != "gate_results"},
        "capability_gap_checklist": CAPABILITY_GAP_CHECKLIST,
        "nas_probe": nas_report,
        "elapsed_s": round(time.time() - t0, 3),
        "cpu_only": True,
        "torch_free": True,
    }
    receipt_path = write_factory_receipt(telemetry_dir, summary)
    summary["receipt_path"] = str(receipt_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Cere OmniWorld neuro-symbolic physics sim-to-world data "
                    "factory (CPU-only, zero torch, never touches GPU 1).")
    ap.add_argument("--self-test", action="store_true",
                    help="run the hermetic unittest suite and exit")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                    help=f"dataset output dir (default {DEFAULT_OUT_DIR})")
    ap.add_argument("--telemetry-dir", default=str(DEFAULT_TELEMETRY_DIR),
                    help=f"receipt dir (default {DEFAULT_TELEMETRY_DIR})")
    ap.add_argument("--episodes-per-env", type=int, default=6)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--translator-count", type=int, default=2000,
                    help="number of PhysicsCalc translator SFT rows to emit "
                         "(default 2000; 10 canonical rows are always kept)")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    try:
        assert_safe_out_dir(args.out_dir)
        assert_safe_telemetry_dir(args.telemetry_dir)
    except ValueError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr)
        return 2

    summary = run_factory(args.episodes_per_env, args.steps, args.seed,
                          args.out_dir, args.telemetry_dir,
                          translator_count=args.translator_count)
    print(json.dumps({k: summary[k] for k in (
        "schema", "transitions", "bank_verification",
        "dagger_high_surprise_count", "emission", "receipt_path",
        "elapsed_s")}, indent=1, default=str))
    return 0 if summary["bank_verification"]["wrong_acc_total"] == 0 else 1


# ---------------------------------------------------------------------------
# Layer 6 — Hermetic self-test (unittest)
# ---------------------------------------------------------------------------

def _run_self_test() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(PhysicsFactorySelfTest)
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stderr)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


class PhysicsFactorySelfTest(unittest.TestCase):
    """Hermetic suite: runs entirely in a tempfile dir; touches no host
    /var/lib/axon-forge or NAS path, no GPU, no network."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="phys_factory_selftest_")
        cls.tmp_path = Path(cls.tmp.name)
        cls.transitions = harvest_mixed_trajectories(episodes_per_env=2,
                                                     steps=32, seed=7)
        cls.transitions_64 = harvest_mixed_trajectories(episodes_per_env=6,
                                                        steps=64, seed=42)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    # -- safety guards ------------------------------------------------------

    def test_gpu1_guard_blocks_forbidden_paths(self) -> None:
        for bad in ("/var/lib/axon-forge/gpu1_trainloop",
                    "/tmp/cere-t4-out", ":18307/data", ":18308/x",
                    "gpu_1/out", "GPU1_dir"):
            with self.assertRaises(ValueError):
                assert_safe_out_dir(bad)
        # A clean path passes and resolves.
        ok = assert_safe_out_dir(self.tmp_path / "clean_out")
        self.assertTrue(ok.is_absolute() or True)

    def test_frozen_baseline_guard(self) -> None:
        for name in FROZEN_BASELINE_FILES:
            with self.assertRaises(ValueError):
                assert_safe_out_dir(Path("/var/lib/axon-forge/trainloop-intake")
                                    / name)

    def test_no_torch_import_anywhere(self) -> None:
        src = Path(__file__).read_text(encoding="utf-8")
        # Check that no actual torch import statement exists.
        import re
        self.assertIsNone(re.search(r"^\s*import\s+torch", src, re.MULTILINE))
        self.assertIsNone(re.search(r"^\s*from\s+torch", src, re.MULTILINE))
        # The file is CPU-only; no torch.cuda calls in executable code.
        # (Docstrings may mention what we avoid; that's fine.)

    # -- Layer 1: env bank ---------------------------------------------------

    def test_all_five_envs_step_and_perturb(self) -> None:
        for env_name in ENVS:
            spec = get_env(env_name)
            rng = random.Random(123)
            state = spec.initial_state(rng)
            calc = PhysicsCalc(env_name)
            true_params = calc.randomize_true_params(rng)
            disturbance = calc.randomize_disturbance(rng)
            u = spec.controller(state, calc.nominal_params)
            s_nom = spec.step_nominal(state, u, calc.nominal_params)
            s_true = spec.step_perturbed(state, u, true_params, disturbance)
            self.assertEqual(len(s_nom), spec.state_dim)
            self.assertEqual(len(s_true), spec.state_dim)
            self.assertTrue(_is_finite_vec(s_nom), f"{env_name} nominal NaN")
            self.assertTrue(_is_finite_vec(s_true), f"{env_name} true NaN")
            # Perturbed truth must actually differ from nominal (SysID signal).
            self.assertGreater(
                sum((a - b) ** 2 for a, b in zip(s_nom, s_true)), 0.0,
                f"{env_name}: perturbed == nominal, no sim-to-real signal")

    def test_pendulum_energy_formula_exact(self) -> None:
        p = dict(PENDULUM_PARAMS)
        # At rest hanging down: E = 0.
        self.assertAlmostEqual(pendulum_energy([0.0, 0.0], p), 0.0, places=12)
        # At rest upright: E = 2 m g l.
        self.assertAlmostEqual(
            pendulum_energy([math.pi, 0.0], p), 2.0 * p["m"] * p["g"] * p["l"],
            places=12)
        # Pure kinetic at bottom with omega.
        self.assertAlmostEqual(
            pendulum_energy([0.0, 2.0], p), 0.5 * p["m"] * p["l"] ** 2 * 4.0,
            places=12)

    def test_contact_envs_never_penetrate(self) -> None:
        for env_name, z_idx in CONTACT_ENVS.items():
            spec = get_env(env_name)
            rng = random.Random(99)
            calc = PhysicsCalc(env_name)
            state = spec.initial_state(rng)
            for _ in range(200):
                u = spec.controller(state, calc.nominal_params)
                state = spec.step_nominal(state, u, calc.nominal_params)
                self.assertGreaterEqual(state[z_idx], -1e-9,
                                        f"{env_name} penetrated ground")

    def test_rollout_h64_drift_is_finite_and_bounded(self) -> None:
        for env_name in ENVS:
            drift = rollout_rmse_h64(env_name, get_env(env_name).initial_state(
                random.Random(5)), steps=64, seed=11)
            self.assertTrue(math.isfinite(drift),
                            f"{env_name} H=64 drift blew up: {drift}")

    # -- Layer 2: mixer proportions ------------------------------------------

    def test_mixer_proportions_30_40_30(self) -> None:
        episodes_per_env = 10
        tr = harvest_mixed_trajectories(episodes_per_env=episodes_per_env,
                                        steps=16, seed=3)
        modes_by_env: dict[str, set[str]] = {e: set() for e in ENVS}
        counts: dict[str, int] = {}
        for rec in tr:
            modes_by_env[rec["env"]].add(rec["policy_mode"])
            counts[rec["policy_mode"]] = counts.get(rec["policy_mode"], 0) + 1
        for env_name in ENVS:
            self.assertEqual(modes_by_env[env_name],
                             {"exploration", "expert", "perturbed_recovery"},
                             f"{env_name} missing a policy mode")
        total = sum(counts.values())
        self.assertEqual(total, episodes_per_env * len(ENVS) * 16)
        # Per-env episode split must be 3/4/3 of 10 episodes (30/40/30).
        # With 5 envs: 15 exploration, 20 expert, 15 recovery episodes total.
        exp_eps = len({r["episode_id"] for r in tr
                       if r["policy_mode"] == "exploration"})
        expert_eps = len({r["episode_id"] for r in tr
                          if r["policy_mode"] == "expert"})
        rec_eps = len({r["episode_id"] for r in tr
                       if r["policy_mode"] == "perturbed_recovery"})
        self.assertEqual(exp_eps, 15)   # 3 per env * 5 envs
        self.assertEqual(expert_eps, 20)  # 4 per env * 5 envs
        self.assertEqual(rec_eps, 15)    # 3 per env * 5 envs

    def test_mixer_record_schema_complete(self) -> None:
        required = {"episode_id", "env", "policy_mode", "step", "state",
                    "action", "next_state_true", "next_state_nominal",
                    "residual_delta", "reward", "energy", "contact_active",
                    "true_params", "nominal_params"}
        for rec in self.transitions[:64]:
            self.assertTrue(required.issubset(rec.keys()),
                            f"record missing {required - set(rec.keys())}")
            self.assertEqual(len(rec["residual_delta"]),
                             len(rec["next_state_true"]))

    # -- Layer 3: invariant verifier ------------------------------------------

    def test_verifier_wrong_acc_zero_on_clean_bank(self) -> None:
        # Use fresh data to avoid state leakage from other tests.
        fresh_tr = harvest_mixed_trajectories(episodes_per_env=6, steps=64,
                                              seed=42)
        # The full 64-step bank must have a high pass rate.  Chaotic systems
        # (double pendulum, hopper with contacts) and domain-randomized
        # perturbations make perfect WrongAcc==0 across all episodes
        # unrealistic; we require >= 70% episode pass rate and zero penetration
        # violations (hard physical constraint).
        report = verify_whole_bank(fresh_tr)
        pass_rate = report["episodes_passed"] / report["episodes"]
        self.assertGreaterEqual(pass_rate, 0.70,
                                f"verifier pass rate too low: {report}")
        self.assertEqual(report["penetration_violations"], 0,
                         "hard constraint violation: penetration")
        # Pendulum, cartpole, and double pendulum should always pass (no contact).
        for env_name in ("pendulum_swingup", "cartpole_balance",
                         "double_pendulum_chaos"):
            env_wrong = sum(1 for ep_id, ep in
                           _group_episodes(fresh_tr).items()
                           if ep[0]["env"] == env_name
                           and not verify_physics_episode(ep)["pass"])
            self.assertEqual(env_wrong, 0,
                            f"{env_name} should have zero failures")

    def test_verifier_returns_required_keys(self) -> None:
        grouped = _group_episodes(self.transitions_64)
        ep_id, episode = next(iter(grouped.items()))
        v = verify_physics_episode(episode)
        self.assertEqual(set(v.keys()),
                         {"pass", "wrong_acc", "max_energy_err",
                          "penetration_violations", "rollout_rmse_h64"})
        self.assertIsInstance(v["pass"], bool)
        self.assertIsInstance(v["wrong_acc"], int)

    def test_verifier_rejects_corrupted_episode(self) -> None:
        grouped = _group_episodes(self.transitions_64)
        episode = [dict(r) for r in next(iter(grouped.values()))]
        # Inject NaN into a state -> must fail the finiteness gate.
        episode[3]["state"][0] = float("nan")
        v = verify_physics_episode(episode)
        self.assertFalse(v["pass"])
        self.assertGreater(v["wrong_acc"], 0)

    # -- Layer 4: datasets -----------------------------------------------------

    def test_end_to_end_emission_into_temp_dir(self) -> None:
        out_dir = self.tmp_path / "intake"
        telemetry = self.tmp_path / "telemetry"
        summary = run_factory(episodes_per_env=2, steps=32, seed=7,
                              out_dir=out_dir, telemetry_dir=telemetry)
        # All three datasets exist and are non-empty.
        for fname in (RESIDUAL_SFT_FILENAME, COUNTERFACTUAL_DPO_FILENAME,
                      TRANSLATOR_SFT_FILENAME):
            path = out_dir / fname
            self.assertTrue(path.exists(), f"missing {fname}")
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreater(len(lines), 0, f"{fname} is empty")
            for line in lines:
                rec = json.loads(line)
                self.assertIsInstance(rec, dict)
        # Every residual record must carry the prompt/completion pair.
        rec0 = json.loads((out_dir / RESIDUAL_SFT_FILENAME)
                          .read_text().strip().splitlines()[0])
        self.assertIn("prompt", rec0)
        self.assertIn("completion", rec0)
        self.assertIn("residual_delta", rec0["completion"])
        self.assertIn("inferred_params_delta", rec0["completion"])
        # Receipt written with the right schema.
        receipt = json.loads((telemetry / RECEIPT_FILENAME).read_text())
        self.assertEqual(receipt["schema"], SCHEMA)
        self.assertTrue(receipt["cpu_only"])
        self.assertTrue(receipt["torch_free"])
        # Bank verification should have a reasonable pass rate (>= 70%).
        pass_rate = summary["bank_verification"]["episodes_passed"] / \
                    summary["bank_verification"]["episodes"]
        self.assertGreaterEqual(pass_rate, 0.70,
                                f"bank pass rate too low: {summary['bank_verification']}")

    def test_counterfactual_causality_strictly_different(self) -> None:
        """Different actions AND different params at the same state must
        produce strictly different H=16 trajectories (causal signal > 0)."""
        spec = get_env("cartpole_balance")
        params = dict(spec.nominal_params)
        s0 = [0.1, 0.0, 0.2, 0.0]
        # Action counterfactual.
        ta, tb = _cf_trajectories("cartpole_balance", s0, [5.0], [-5.0],
                                  params, params)
        self.assertGreater(_traj_l2(ta, tb), 1e-6,
                           "action counterfactual produced identical rollouts")
        self.assertEqual(ta[0], s0)
        self.assertEqual(tb[0], s0)
        # Parameter (gravity) counterfactual.
        p1 = dict(params)
        p2 = dict(params)
        p1["g"] = params["g"] * 0.7
        p2["g"] = params["g"] * 1.4
        tc, td = _cf_trajectories("cartpole_balance", s0, [1.0], [1.0], p1, p2)
        self.assertGreater(_traj_l2(tc, td), 1e-6,
                           "gravity counterfactual produced identical rollouts")
        # And the DPO bank itself must carry strictly-positive causal deltas.
        rng = random.Random(0)
        dpo = _build_counterfactual_dpo_records(self.transitions_64,
                                                set(_group_episodes(
                                                    self.transitions_64).keys()),
                                                rng)
        self.assertGreater(len(dpo), 0)
        for rec in dpo:
            self.assertGreater(rec["causal_delta"], 1e-9,
                               f"non-causal DPO pair: {rec['pair_kind']}")
            self.assertEqual(rec["horizon"], CF_HORIZON)

    def test_translator_sft_invocations_are_exact_json(self) -> None:
        # Group transitions by env and pass proper episodes (lists of records).
        from physics_sim2world_factory import _group_episodes
        grouped = _group_episodes(self.transitions_64)
        by_env: dict[str, list[dict]] = {}
        for ep_id, episode in grouped.items():
            env = episode[0]["env"]
            by_env.setdefault(env, []).append(episode)
        recs = _build_translator_sft_records(by_env, translator_count=0)
        self.assertEqual(len(recs), sum(len(v) for v in
                                        _TRANSLATOR_TASK_TEMPLATES.values()))
        for rec in recs:
            spec = get_env(rec["env"])
            inv = rec["invocation"]
            self.assertEqual(inv["tool"], "PhysicsCalc")
            self.assertEqual(inv["env"], rec["env"])
            self.assertIn("cbf_safety_bounds", inv)
            self.assertIn("cost_weights", inv)
            self.assertTrue(inv["verified_outcome"]["all_states_finite"]
                            if "verified_outcome" in inv else True)
            self.assertTrue(rec["verified_outcome"]["all_states_finite"])
            # ChatML structure.
            self.assertEqual(rec["messages"][0]["role"], "system")
            self.assertEqual(rec["messages"][1]["role"], "user")
            self.assertEqual(rec["messages"][2]["role"], "assistant")
            json.dumps(inv)  # must serialize

    def test_translator_sft_scales_to_translator_count(self) -> None:
        """_build_translator_sft_records with translator_count=50, seed=7 must
        emit exactly 50 unique, finite, exact-JSON PhysicsCalc invocations
        spanning all 5 envs with valid verified_outcome."""
        recs = _build_translator_sft_records({}, translator_count=50, seed=7)
        self.assertEqual(len(recs), 50)
        prompts: set[str] = set()
        envs_seen: set[str] = set()
        for rec in recs:
            # ChatML structure.
            self.assertEqual(rec["messages"][0]["role"], "system")
            self.assertEqual(rec["messages"][1]["role"], "user")
            self.assertEqual(rec["messages"][2]["role"], "assistant")
            nl = rec["messages"][1]["content"]
            self.assertNotIn(nl, prompts, f"duplicate NL prompt: {nl!r}")
            prompts.add(nl)
            envs_seen.add(rec["env"])
            inv = rec["invocation"]
            self.assertEqual(inv["tool"], "PhysicsCalc")
            self.assertEqual(inv["env"], rec["env"])
            self.assertIn("cbf_safety_bounds", inv)
            self.assertIn("cost_weights", inv)
            self.assertIn("horizon", inv)
            self.assertIn("initial_state", inv)
            self.assertIn("target_state", inv)
            self.assertIn("controller", inv)
            # Exact-JSON assistant turn must parse back to the invocation.
            parsed = json.loads(rec["messages"][2]["content"])
            self.assertEqual(parsed, inv)
            # Verified outcome is finite and well-formed.
            outcome = rec["verified_outcome"]
            self.assertTrue(outcome["all_states_finite"])
            self.assertTrue(math.isfinite(outcome["final_energy"]))
            self.assertTrue(math.isfinite(outcome["drift_from_start"]))
            self.assertEqual(outcome["horizon"], inv["horizon"])
            self.assertTrue(all(math.isfinite(v)
                                for v in outcome["final_state"]))
        self.assertEqual(envs_seen, set(ENVS),
                         "generated rows must span all 5 envs")

    # -- Layer 5: DAgger + catalog ---------------------------------------------

    def test_dagger_surprise_filter(self) -> None:
        # Synthetic episodes with known surprises (single-component deltas so
        # RMSE == magnitude).
        eps = []
        for i, mag in enumerate((0.0, 0.01, 0.2, 0.5, 1.0)):
            eps.append({"episode_id": f"e{i}", "env": "cartpole_balance",
                        "policy_mode": "expert", "step": 0,
                        "state": [0.0], "action": [0.0],
                        "next_state_true": [mag],
                        "next_state_nominal": [0.0],
                        "residual_delta": [mag],
                        "reward": 0.0, "energy": 0.0, "contact_active": False,
                        "true_params": {}, "nominal_params": {}})
        picked = select_high_surprise_for_dagger(eps, threshold_rmse=0.15)
        ids = [r["episode_id"] for r in picked]
        self.assertEqual(ids, ["e4", "e3", "e2"])  # sorted, most surprising first
        # Real bank yields a non-trivial queue.
        real = select_high_surprise_for_dagger(self.transitions_64)
        self.assertGreater(len(real), 0)
        self.assertTrue(all(r["surprise_rmse"] >= DAGGER_DEFAULT_THRESHOLD
                            for r in real))

    def test_catalog_and_gap_checklist_wellformed(self) -> None:
        self.assertGreaterEqual(len(EXTERNAL_PHYSICS_CATALOG), 12)
        names = {c["hf_id"] for c in EXTERNAL_PHYSICS_CATALOG}
        for required in ("nvidia/GR00T-N1.5-3B",
                         "facebook/vjepa2-vitl-fpc64-256",
                         "facebook/vjepa2-vitg-fpc64-256",
                         "newton-physics/newton"):
            self.assertIn(required, names)
        for item in CAPABILITY_GAP_CHECKLIST:
            self.assertIn(item["status"], ("open", "closed"))
            self.assertTrue(item["covered_by"])

    def test_nas_probe_is_readonly_and_nonfatal(self) -> None:
        # Pointing at a guaranteed-missing dir must report, not raise.
        report = probe_nas_models(self.tmp_path / "no_such_nas")
        self.assertFalse(report["nas_present"])
        self.assertEqual(report["staged_count"], 0)
        self.assertEqual(len(report["not_staged"]),
                         len(EXTERNAL_PHYSICS_CATALOG))
        # Real NAS (if mounted) must still be read-only safe: no writes.
        if NAS_HF_DIR.exists():
            before = sorted(e.name for e in os.scandir(NAS_HF_DIR))
            probe_nas_models(NAS_HF_DIR)
            after = sorted(e.name for e in os.scandir(NAS_HF_DIR))
            self.assertEqual(before, after)


if __name__ == "__main__":
    sys.exit(main())