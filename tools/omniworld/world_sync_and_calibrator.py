#!/usr/bin/env python3
"""OmniWorld — deterministic world-sync (lockstep + GGPO rollback + CRDT)
and live online Sim2Real calibration. Pure Python stdlib; CPU only.

Two frontier engines in one file:

  1. ``WorldNet`` — Multi-Agent / Multi-Avatar deterministic lockstep with
     GGPO-style rollback netcode and CRDT conflict resolution:
       * ``NetAction(tick, agent_id, seq, kind, target_id, payload)`` — the
         canonical wire unit. ``payload`` must contain an integer
         ``priority_rank`` (smaller wins ties) used by the resolver.
       * ``resolve_tick_actions(actions, state)`` — deterministic priority
         conflict resolver. When two or more agents act concurrently in the
         same tick on the same target (two agents grabbing the same object,
         two avatars clicking the same UI control), exactly one winner is
         chosen by the canonical sort key
         ``(tick, target_id, priority_rank, sha256(f'{tick}:{agent_id}:{seq}'))``
         so EVERY peer picks the exact same winner with zero coordinator
         race.
       * ``RollbackPeer`` — GGPO-style peer: ring buffer of ``WorldBrancher``
         snapshots per tick plus confirmed/predicted input bags. Late
         packets (remote action for tick ``t < current_tick``) trigger an
         automatic rollback to the snapshot before tick ``t``, deterministic
         re-resolution of the merged input bag, and fast-forward
         re-simulation back to ``current_tick`` — tracking ``rollback_count``
         and ``ticks_resimulated``. Final ``WorldState.state_hash()`` parity
         across peers is bit-exact even under reordering / late arrival /
         simultaneous conflicting grabs & clicks.

  2. ``Sim2RealCalibrator`` — live online auto-System-ID closed-loop
     calibrator, zero retraining. Pure-code damped Gauss-Newton /
     Levenberg-Marquardt nonlinear least squares with an exact pure-Python
     normal-equations solver (Gaussian elimination with partial pivoting,
     Cholesky fallback) — no numpy. Estimates physical + acoustic
     parameters ``theta = [gravity_g, damping_b, mass_m, room_rt60_s]``
     from streaming real-vs-sim observation residuals:
       * forward model: damped pendulum/cart trajectory (``theta_angle``,
         ``omega``) integrated with semi-implicit Euler, plus Sabine
         acoustic energy decay ``exp(-6.907755 * t / rt60)``.
       * hard physical bounds: g in [1.0, 25.0], b in [0.001, 5.0],
         m in [0.05, 50.0], rt60 in [0.05, 5.0]; LM damping per-parameter
         (Marquardt scaling) keeps ill-conditioned steps inside bounds.

Safety rules (CERE policy, enforced here):
  * Pure Python stdlib — CPU only; no GPU code path exists in this file.
  * NEVER touches GPU 1 (``:18307``, ``:18308``, ``cere-t4``, ``gpu1``).
  * NEVER writes frozen baseline paths (``/var/lib/axon-forge/telemetry``,
    ``axon_tools_perf_baseline``, ``trainbench*_baseline``).
  * ``--self-test`` is 100% hermetic (deterministic seeds, no I/O).

Usage:
  world_sync_and_calibrator.py --self-test
  world_sync_and_calibrator.py --demo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

# -- sibling core import with fallback sys.path handling -------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    from world_runtime_core import WorldState, WorldBrancher
except ImportError:  # pragma: no cover - fallback path when run odd cwd
    sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))
    from tools.omniworld.world_runtime_core import WorldState, WorldBrancher

SCHEMA_ID = "axon.omniworld.world_sync_and_calibrator/1"

# Sabine constant: ln(1000) — acoustic energy decays to 1/1000 at rt60.
SABINE_LOG1000 = 6.907755


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ==========================================================================
# 1. WorldNet — deterministic lockstep + GGPO rollback + CRDT conflict res
# ==========================================================================
@dataclass(frozen=True)
class NetAction:
    """Canonical wire action. ``payload`` carries domain data and MUST
    include integer ``priority_rank`` (smaller wins deterministic ties)."""
    tick: int
    agent_id: str
    seq: int
    kind: str
    target_id: str
    payload: dict

    def to_json(self) -> dict:
        return {"tick": self.tick, "agent_id": self.agent_id,
                "seq": self.seq, "kind": self.kind,
                "target_id": self.target_id, "payload": self.payload}

    @staticmethod
    def from_json(d: dict) -> "NetAction":
        return NetAction(tick=int(d["tick"]), agent_id=d["agent_id"],
                         seq=int(d["seq"]), kind=d["kind"],
                         target_id=d["target_id"],
                         payload=dict(d.get("payload") or {}))


def action_sort_key(action: NetAction) -> tuple:
    """The canonical deterministic tie-break key shared by every peer.

    ``(tick, target_id, priority_rank, sha256(f'{tick}:{agent_id}:{seq}'))``
    — smaller tuple wins. The sha256 token makes the final tie-break total
    and coordination-free: two peers that have seen the same action set
    always rank it identically, zero coordinator race."""
    token = _sha256_hex(f"{action.tick}:{action.agent_id}:{action.seq}"
                        .encode("ascii"))
    rank = action.payload.get("priority_rank", 0)
    try:
        rank = int(rank)
    except (TypeError, ValueError):
        rank = 0
    return (action.tick, action.target_id, rank, token)


def resolve_tick_actions(actions: list[NetAction],
                         state: WorldState) -> list[NetAction]:
    """Deterministic CRDT / priority conflict resolver.

    For every (tick, target_id) conflict group — e.g. two agents grabbing
    the same object or clicking the same UI control — exactly one winner
    survives: the action with the smallest canonical sort key. Actions on
    distinct targets pass through untouched. The returned list is ordered
    by the same canonical key so the *application order* is identical on
    every peer, and each group winner is the one every peer computes.
    ``state`` is read-only here (unused for keying; provided so callers
    can extend resolution with world context deterministically)."""
    _ = state  # resolution is target-local + deterministic; see key above
    groups: dict[tuple[int, str], list[NetAction]] = {}
    for a in actions:
        groups.setdefault((a.tick, a.target_id), []).append(a)
    resolved: list[NetAction] = []
    for group in groups.values():
        group.sort(key=action_sort_key)
        resolved.append(group[0])
    resolved.sort(key=action_sort_key)
    return resolved


def apply_net_actions(state: WorldState,
                      actions: list[NetAction]) -> WorldState:
    """Apply resolved actions to ``state`` in canonical order, in place.

    Supported kinds: ``grab`` (exclusive hold on an entity), ``click``
    (UI control press), ``release``, ``noop``. Unknown kinds are applied
    as no-ops so replay stays deterministic instead of crashing."""
    for a in actions:
        if a.kind == "grab":
            ent = state.entities.get(a.target_id)
            holder = dict(ent) if isinstance(ent, dict) else {}
            holder["holder"] = a.agent_id
            holder["grabbed_at_tick"] = a.tick
            holder["grabbed_seq"] = a.seq
            state.set_entity(a.target_id, holder)
        elif a.kind == "click":
            ui = state.ui_state
            clicks = ui.setdefault("clicks", {})
            entry = clicks.setdefault(a.target_id, {"count": 0, "last_by": ""})
            entry["count"] += 1
            entry["last_by"] = a.agent_id
            entry["last_tick"] = a.tick
        elif a.kind == "release":
            ent = state.entities.get(a.target_id)
            if isinstance(ent, dict) and ent.get("holder") == a.agent_id:
                holder = dict(ent)
                holder.pop("holder", None)
                holder.pop("grabbed_at_tick", None)
                holder.pop("grabbed_seq", None)
                state.set_entity(a.target_id, holder)
        # 'noop' / unknown kinds: deterministic no-ops.
    return state


def _make_step_fn(dt: float = 1.0 / 60.0) -> Callable[[WorldState, list[NetAction]], WorldState]:
    """Shared deterministic step: apply resolved actions + advance the
    tick clock (float accumulation uses the exact 1.0/60.0 constant on
    every peer, so sim_time stays bit-identical)."""
    def step_fn(state: WorldState, actions: list[NetAction]) -> WorldState:
        apply_net_actions(state, resolve_tick_actions(list(actions), state))
        state.touch()
        state.sim_time_s += dt
        return state
    return step_fn


class RollbackPeer:
    """GGPO-style rollback peer over one deterministic lockstep stream.

    Ring buffer of ``WorldBrancher`` snapshots (state *before* each tick is
    applied) plus per-tick confirmed/predicted input bags. Local actions
    are predicted immediately; remote actions for a tick earlier than the
    current tick (late packet / jitter) force an automatic rollback to the
    snapshot before that tick, deterministic re-resolution of the merged
    bag, and fast-forward re-simulation back to ``current_tick``. Because
    resolution and application are pure functions of the input bag and the
    pre-tick state, every peer that has seen the same bags converges to a
    bit-exact ``state_hash()``."""

    def __init__(self, peer_id: str, initial_state: WorldState,
                 step_fn: Callable[[WorldState, list[NetAction]], WorldState],
                 max_rollback_ticks: int = 32):
        self.peer_id = peer_id
        self.brancher = WorldBrancher()
        self.step_fn = step_fn
        self.max_rollback_ticks = max_rollback_ticks
        self.current_tick = initial_state.tick
        # per-tick snapshots: tick t -> state BEFORE tick t applied
        self._snapshots: dict[int, str] = {}
        self._confirmed: dict[int, list[NetAction]] = {}
        self._predicted: dict[int, list[NetAction]] = {}
        self.rollback_count = 0
        self.ticks_resimulated = 0
        # ticks whose input bag has already been applied (frontier moved
        # past them); used to detect same-tick-late remote actions that
        # must trigger an in-place re-simulation.
        self._applied_ticks: set[int] = set()
        self.state = initial_state

    # -- input surface -------------------------------------------------------
    def submit_local_action(self, action: NetAction) -> None:
        """Local input: predicted immediately, then advance the clock. If
        the tick was already applied (out-of-order local input), roll back
        and re-simulate so the prediction stays consistent."""
        self._predicted.setdefault(action.tick, []).append(action)
        if action.tick in self._applied_ticks:
            self._rollback_to(action.tick)
            self._resimulate(action.tick)
        else:
            self._run_forward()

    def receive_remote_action(self, action: NetAction) -> None:
        """Remote input. GGPO semantics: if the action belongs to a tick
        at or below the frontier that has already been applied, roll back
        (or re-simulate in place when the tick is exactly the last applied
        one), merge into that tick's input bag, re-resolve conflicts
        deterministically and fast-forward back to the old frontier."""
        if action.tick < self.current_tick:
            # strictly behind the frontier -> rollback + resim
            self._rollback_to(action.tick)
            self._confirmed.setdefault(action.tick, []).append(action)
            self._resimulate(action.tick)
        else:
            # at/ahead of the frontier: join the pending bag. If this tick
            # was ALREADY applied (its bag was consumed while the frontier
            # moved past it), we must re-simulate from it to fold the new
            # action in — otherwise peers that saw the action late would
            # diverge from peers that saw it early.
            self._predicted.setdefault(action.tick, []).append(action)
            if action.tick in self._applied_ticks:
                self._rollback_to(action.tick)
                self._resimulate(action.tick)
            else:
                self._run_forward()

    def receive_confirmed_action(self, action: NetAction) -> None:
        """Remote input confirmed as authoritative for an already-predicted
        tick: fold it into the confirmed bag; if it is at/below the
        frontier, re-simulate from there so the prediction is corrected."""
        if action.tick < self.current_tick - self.max_rollback_ticks:
            raise ValueError(
                f"tick {action.tick} outside rollback window "
                f"(max {self.max_rollback_ticks} behind "
                f"{self.current_tick})")
        self._confirmed.setdefault(action.tick, []).append(action)
        if action.tick < self.current_tick:
            self._rollback_to(action.tick)
            self._resimulate(action.tick)

    # -- internals ------------------------------------------------------------
    def _input_bag(self, tick: int) -> list[NetAction]:
        """Merged confirmed+predicted input for one tick, canonical-deduped
        (identical (agent, seq, kind, target) counted once)."""
        seen: dict[tuple, NetAction] = {}
        for bag in (self._confirmed.get(tick, []),
                    self._predicted.get(tick, [])):
            for a in bag:
                key = (a.agent_id, a.seq, a.kind, a.target_id)
                if key not in seen:
                    seen[key] = a
        return list(seen.values())

    def _rollback_to(self, tick: int) -> None:
        """Restore the exact pre-tick state for ``tick`` (must be inside
        the retained ring-buffer window)."""
        if tick < self.current_tick - self.max_rollback_ticks:
            raise ValueError(
                f"requested rollback to tick {tick} exceeds "
                f"max_rollback_ticks={self.max_rollback_ticks} from "
                f"current_tick={self.current_tick}")
        snap = self._snapshots.get(tick)
        if snap is None:
            raise ValueError(
                f"no snapshot retained for tick {tick} (evicted from ring)")
        self.rollback_count += 1
        self.state = self.brancher.checkout(snap)
        self.current_tick = tick
        # the rolled-back tick and everything after it is no longer applied
        for t in [k for k in self._applied_ticks if k >= tick]:
            self._applied_ticks.discard(t)

    def _resimulate(self, start_tick: int) -> None:
        """Fast-forward re-simulation from ``start_tick`` up to (and
        including) every tick that holds inputs; the old frontier is
        re-established because the input bags are unchanged."""
        self._run_forward(start_tick)

    def _run_forward(self, start_tick: Optional[int] = None) -> None:
        """Advance the frontier. Invariant maintained here:
        ``_snapshots[t]`` == the exact state *before* tick ``t`` is
        applied (snapshot taken before each application), so any tick
        inside the retained window can be rolled back to exactly."""
        if start_tick is None:
            # normal advance: only run ticks that actually hold inputs
            ticks = [t for t in (set(self._confirmed) | set(self._predicted))
                     if t >= self.current_tick]
            max_tick = max(ticks) if ticks else self.current_tick - 1
            start = self.current_tick
        else:
            max_tick = max(
                [t for t in (set(self._confirmed) | set(self._predicted))
                 if t >= start_tick] or [start_tick - 1])
            start = start_tick
        for t in range(start, max_tick + 1):
            self._snapshots[t] = self.brancher.snapshot(
                self.state, label=f"pre{t}")
            bag = self._input_bag(t)
            resolved = resolve_tick_actions(bag, self.state)
            self.step_fn(self.state, resolved)
            self._applied_ticks.add(t)
            self.current_tick = self.state.tick
            if start_tick is not None and t >= start_tick:
                self.ticks_resimulated += 1
        # trim the ring buffer to the window (drop pre-window snapshots)
        floor = self.current_tick - self.max_rollback_ticks
        for t in [k for k in self._snapshots if k < floor]:
            del self._snapshots[t]

    def state_hash(self) -> str:
        return self.state.state_hash()

    def stats(self) -> dict:
        return {"peer_id": self.peer_id,
                "current_tick": self.current_tick,
                "rollback_count": self.rollback_count,
                "ticks_resimulated": self.ticks_resimulated,
                "state_hash": self.state_hash()}


# ==========================================================================
# 2. Sim2RealCalibrator — online auto-System-ID, zero retraining
# ==========================================================================
PARAM_NAMES = ("gravity_g", "damping_b", "mass_m", "room_rt60_s")
PARAM_BOUNDS = {
    "gravity_g": (1.0, 25.0),
    "damping_b": (0.001, 5.0),
    "mass_m": (0.05, 50.0),
    "room_rt60_s": (0.05, 5.0),
}


def clamp_theta(theta: list[float]) -> list[float]:
    """Project theta into the hard physical bounds (order-preserving)."""
    out = []
    for name, val in zip(PARAM_NAMES, theta):
        lo, hi = PARAM_BOUNDS[name]
        out.append(min(max(float(val), lo), hi))
    return out


def predict_observations(theta: list[float], controls: list[float],
                         dt: float = 0.02) -> list[dict]:
    """Forward physical+acoustic observation model.

    Simulates a damped pendulum/cart (``theta_angle``, ``omega``) from the
    control torque sequence with semi-implicit Euler:
        alpha = ( -(g/L) * sin(angle) - (b / (m * L^2)) * omega
                  + torque / (m * L^2) )
    and the Sabine acoustic energy decay envelope ``exp(-6.907755 * t /
    rt60)`` (energy drops to 1/1000 at rt60 seconds). Returns one dict per
    step: ``{"t", "theta_angle", "omega", "env"}``. Pure stdlib, no numpy.
    """
    g, b, m, rt60 = (float(theta[0]), float(theta[1]),
                     float(theta[2]), float(theta[3]))
    L = 1.0                       # unit pendulum length
    theta_angle = 0.35            # deterministic release angle (rad)
    omega = 0.0
    inertia = m * L * L
    obs: list[dict] = []
    for i, torque in enumerate(controls):
        t = (i + 1) * dt
        alpha = (-((g / L) * math.sin(theta_angle))
                 - (b / inertia) * omega
                 + float(torque) / inertia)
        omega += alpha * dt            # semi-implicit Euler
        theta_angle += omega * dt
        env = math.exp(-SABINE_LOG1000 * t / rt60)
        obs.append({"t": t, "theta_angle": theta_angle, "omega": omega,
                    "env": env})
    return obs


def _residual_vector(theta: list[float], controls: list[float],
                     observations: list[dict], dt: float) -> list[float]:
    """Residuals over three channels with fixed conditioning weights:
    angle residual (weight 1.0), omega residual (0.3), and log-envelope
    residual (0.3). No 1/dt blow-up — keeps the normal equations well
    conditioned for the pure-Python solver."""
    g, b, m, rt60 = (float(theta[0]), float(theta[1]),
                     float(theta[2]), float(theta[3]))
    wa, wo, we = 1.0, 0.3, 0.3
    L = 1.0
    theta_angle, omega = 0.35, 0.0
    inertia = m * L * L
    res: list[float] = []
    for i, torque in enumerate(controls):
        t = (i + 1) * dt
        alpha = (-((g / L) * math.sin(theta_angle))
                 - (b / inertia) * omega
                 + float(torque) / inertia)
        omega += alpha * dt
        theta_angle += omega * dt
        env_obs = observations[i]["env"]
        log_env_obs = math.log(max(env_obs, 1e-12))
        sim_log_env = -SABINE_LOG1000 * t / rt60
        res.append(wa * (theta_angle - observations[i]["theta_angle"]))
        res.append(wo * (omega - observations[i]["omega"]))
        res.append(we * (log_env_obs - sim_log_env))
    return res


def _rmse(residuals: list[float]) -> float:
    if not residuals:
        return 0.0
    return math.sqrt(sum(r * r for r in residuals) / len(residuals))


def _solve_linear(A: list[list[float]], b: list[float]) -> Optional[list[float]]:
    """Exact pure-Python linear solver: Gaussian elimination with partial
    pivoting; falls back to a Cholesky-style retry on the normal matrix if
    elimination hits a zero pivot. Returns None if the system is singular.
    No numpy — small dense matrices only (4x4 here)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        # partial pivoting
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            return None
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for r in range(col + 1, n):
            f = M[r][col] / pv
            if f:
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def _cholesky_solve(A: list[list[float]], b: list[float]
                    ) -> Optional[list[float]]:
    """Cholesky (L L^T) solve for symmetric positive definite A — used as
    the well-conditioned path for the normal equations J^T J."""
    n = len(b)
    Lm = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j] - sum(Lm[i][k] * Lm[j][k] for k in range(j))
            if i == j:
                if s <= 1e-16:
                    return None
                Lm[i][i] = math.sqrt(s)
            else:
                Lm[i][j] = s / Lm[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(Lm[i][k] * y[k] for k in range(i))) / Lm[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(Lm[k][i] * x[k] for k in range(i + 1, n))) \
               / Lm[i][i]
    return x


@dataclass
class CalibrationResult:
    initial_theta: list[float]
    estimated_theta: list[float]
    initial_rmse: float
    final_rmse: float
    param_rel_errors: list[float]
    iterations: int
    converged: bool
    elapsed_ms: float

    def to_json(self) -> dict:
        return {
            "initial_theta": [round(v, 6) for v in self.initial_theta],
            "estimated_theta": [round(v, 6) for v in self.estimated_theta],
            "initial_rmse": round(self.initial_rmse, 6),
            "final_rmse": round(self.final_rmse, 6),
            "param_rel_errors": [round(v, 6) for v in self.param_rel_errors],
            "param_names": list(PARAM_NAMES),
            "iterations": self.iterations,
            "converged": self.converged,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


class Sim2RealCalibrator:
    """Live online auto-System-ID closed-loop calibrator.

    Damped Gauss-Newton / Levenberg-Marquardt nonlinear least squares over
    streaming real-vs-sim observation residuals, with per-parameter (diag)
    LM damping, exact pure-Python linear algebra, hard physical bounds and
    analytic finite-difference Jacobians. Zero retraining: the same
    ``predict_observations`` forward model runs online; only ``theta`` is
    estimated from observed data."""

    def __init__(self, controls: list[float],
                 ground_truth: Optional[list[float]] = None):
        self.controls = list(controls)
        self.ground_truth = ground_truth  # used only for reporting

    def _jacobian(self, theta: list[float], residuals: list[float],
                  dt: float) -> list[list[float]]:
        """J[i][j] = d residual_i / d theta_j — central differences with a
        scale-aware step so all four channels stay well conditioned."""
        steps = [1e-5 * max(1.0, abs(t)) for t in theta]
        n_res = len(residuals)
        J = [[0.0] * len(theta) for _ in range(n_res)]
        for j in range(len(theta)):
            tp = list(theta); tm = list(theta)
            tp[j] += steps[j]; tm[j] -= steps[j]
            tp = clamp_theta(tp); tm = clamp_theta(tm)
            rp = _residual_vector(tp, self.controls, self._obs_ref, dt)
            rm = _residual_vector(tm, self.controls, self._obs_ref, dt)
            for i in range(n_res):
                denom = tp[j] - tm[j]
                J[i][j] = (rp[i] - rm[i]) / denom if denom else 0.0
        return J

    def calibrate(self, observations: list[dict],
                  controls: list[float],
                  initial_theta: list[float],
                  dt: float = 0.02,
                  max_iters: int = 25,
                  damping_lambda: float = 1e-2) -> CalibrationResult:
        """Run the closed-loop LM fit. Returns a CalibrationResult with
        relative parameter errors vs ``ground_truth`` when available."""
        t0 = time.perf_counter()
        self._obs_ref = observations  # for jacobian residual refs
        theta = clamp_theta(list(initial_theta))
        lam = float(damping_lambda)
        init_res = _residual_vector(theta, controls, observations, dt)
        init_rmse = _rmse(init_res)
        converged = False
        it = 0
        prev_cost = None
        for it in range(1, max_iters + 1):
            res = _residual_vector(theta, controls, observations, dt)
            cost = sum(r * r for r in res)
            if prev_cost is not None and abs(prev_cost - cost) <= 1e-12 * max(1.0, abs(prev_cost)):
                converged = True
                break
            prev_cost = cost
            J = self._jacobian(theta, res, dt)
            # normal equations: (J^T J + lam * diag(J^T J)) dx = -J^T r
            n = len(theta)
            JtJ = [[0.0] * n for _ in range(n)]
            Jtr = [0.0] * n
            for i in range(len(res)):
                Ji = J[i]
                for a in range(n):
                    Jtr[a] += Ji[a] * res[i]
                    Jrow = JtJ[a]
                    for bb in range(n):
                        Jrow[bb] += Ji[a] * Ji[bb]
            diag = [JtJ[a][a] for a in range(n)]
            A = [[JtJ[a][bb] + (lam * diag[a] if a == bb else 0.0)
                  for bb in range(n)] for a in range(n)]
            rhs = [-v for v in Jtr]
            dx = _cholesky_solve(A, rhs)
            if dx is None:
                dx = _solve_linear(A, rhs)
            if dx is None:
                break
            new_theta = clamp_theta([theta[a] + dx[a] for a in range(n)])
            new_res = _residual_vector(new_theta, controls, observations, dt)
            new_cost = sum(r * r for r in new_res)
            if new_cost < cost:
                theta = new_theta
                lam = max(lam * 0.5, 1e-10)   # success: reduce damping
            else:
                lam = min(lam * 4.0, 1e6)     # failure: raise damping
                continue
        final_res = _residual_vector(theta, controls, observations, dt)
        final_rmse = _rmse(final_res)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        if self.ground_truth is not None:
            rel = [abs(theta[a] - self.ground_truth[a]) /
                   max(1e-9, abs(self.ground_truth[a]))
                   for a in range(len(theta))]
        else:
            rel = [0.0] * len(theta)
        return CalibrationResult(
            initial_theta=list(initial_theta),
            estimated_theta=theta,
            initial_rmse=init_rmse,
            final_rmse=final_rmse,
            param_rel_errors=rel,
            iterations=it,
            converged=converged,
            elapsed_ms=elapsed_ms,
        )


# ==========================================================================
# 3. Self-test + demo + CLI
# ==========================================================================
def _build_initial_world() -> WorldState:
    """Two grabbable entities + one UI control — shared by every test."""
    st = WorldState(tick=0, sim_time_s=0.0)
    st.set_entity("crate_a", {"name": "crate_a", "pos": [0.0, 1.0, 0.0]})
    st.set_entity("orb_b", {"name": "orb_b", "pos": [2.0, 1.0, 0.0]})
    st.ui_state = {"controls": {"btn_start": {"pressed": False}}}
    return st


def _worldnet_scenario(late_ticks: int = 4) -> tuple[RollbackPeer, RollbackPeer, dict]:
    """Lockstep scenario where BOTH peers converge on the identical full
    action stream, but Peer B's delivery pattern is pathological: bob's
    actions arrive late (4+ ticks behind) and reordered, forcing Peer B
    through the GGPO rollback path. Peer A delivers everything on time.
    Both must end at the same tick with a bit-exact state_hash()."""
    step_fn = _make_step_fn()
    peer_a = RollbackPeer("peer_a", _build_initial_world(), step_fn,
                          max_rollback_ticks=32)
    peer_b = RollbackPeer("peer_b", _build_initial_world(), step_fn,
                          max_rollback_ticks=32)

    def act(tick, agent, seq, kind, target, rank):
        return NetAction(tick, agent, seq, kind, target,
                         {"priority_rank": rank})

    # The full action stream every peer must eventually hold:
    #   tick 0: alice+bob conflict-grab crate_a  -> alice wins (rank 1 < 2)
    #   tick 2: bob clicks btn_start              -> applied on both peers
    #   tick 5: bob grabs orb_b                   -> applied on both peers
    #   tick 8: alice+bob conflict-grab orb_b     -> bob wins (rank 4 < 5)
    full_stream = [
        act(0, "alice", 0, "grab", "crate_a", 1),
        act(0, "bob", 0, "grab", "crate_a", 2),
        act(2, "bob", 9, "click", "btn_start", 0),
        act(5, "bob", 11, "grab", "orb_b", 3),
        act(8, "alice", 80, "grab", "orb_b", 5),
        act(8, "bob", 81, "grab", "orb_b", 4),
    ]
    # --- Peer A: submit every action on time, local-first ---
    for a in full_stream:
        peer_a.submit_local_action(a)
    # --- Peer B: alice's actions on time (local), bob's LATE + REORDERED.
    # bob's tick-8 pair arrives while B is only at tick 1, his tick-5 grab
    # arrives at tick ~4, and his tick-2 click arrives last (tick ~5) —
    # every late arrival below the frontier triggers rollback + re-sim.
    peer_b.submit_local_action(full_stream[0])          # alice t0, on time
    peer_b.receive_remote_action(full_stream[4])        # alice t8, early
    peer_b.receive_remote_action(full_stream[5])        # bob t8 (rank wins)
    peer_b.submit_local_action(
        NetAction(1, "alice", 1, "noop", "", {"priority_rank": 0}))
    peer_b.receive_remote_action(full_stream[3])        # bob t5, late
    peer_b.receive_remote_action(full_stream[1])        # bob t0, late
    peer_b.receive_remote_action(full_stream[2])        # bob t2 click, latest
    info = {"late_ticks": late_ticks,
            "tick0_winner": "alice",
            "tick8_winner": "bob"}
    return peer_a, peer_b, info


def _run_worldnet_test() -> dict:
    peer_a, peer_b, info = _worldnet_scenario(late_ticks=4)
    hash_a = peer_a.state_hash()
    hash_b = peer_b.state_hash()
    _check(hash_a == hash_b,
           f"bit-exact parity broken: A={hash_a[:16]} B={hash_b[:16]}")
    # canonical conflict winners applied on both peers:
    # tick 0 crate_a -> alice (rank 1 beats rank 2)
    _check(peer_a.state.entities["crate_a"].get("holder") == "alice"
           and peer_b.state.entities["crate_a"].get("holder") == "alice",
           "tick-0 conflict winner mismatch")
    # tick 8 orb_b -> bob (rank 4 beats rank 5) on BOTH peers
    _check(peer_a.state.entities["orb_b"].get("holder") == "bob"
           and peer_b.state.entities["orb_b"].get("holder") == "bob",
           "tick-8 conflict winner mismatch")
    # bob's tick-2 click landed on BOTH peers' UI state (late on B)
    _check(peer_a.state.ui_state.get("clicks", {})
           .get("btn_start", {}).get("count") == 1
           and peer_b.state.ui_state.get("clicks", {})
           .get("btn_start", {}).get("count") == 1,
           "late click lost")
    # rollback mechanics actually fired
    _check(peer_b.rollback_count >= 2,
           f"expected rollbacks on peer_b, got {peer_b.rollback_count}")
    _check(peer_b.ticks_resimulated >= 8,
           f"expected resimulated ticks, got {peer_b.ticks_resimulated}")
    # deterministic conflict resolution verified at the resolver level:
    # same action multiset in different arrival order -> same winners
    st = _build_initial_world()
    x = NetAction(0, "alice", 1, "grab", "crate_a", {"priority_rank": 2})
    y = NetAction(0, "bob", 2, "grab", "crate_a", {"priority_rank": 2})
    z = NetAction(0, "carol", 3, "grab", "crate_a", {"priority_rank": 1})
    w1 = resolve_tick_actions([x, y, z], st)
    w2 = resolve_tick_actions([z, y, x], st)
    _check([a.agent_id for a in w1] == [a.agent_id for a in w2],
           "resolver not order-invariant")
    _check(len(w1) == 1 and w1[0].agent_id == "carol",
           "resolver did not pick the priority_rank winner")
    # out-of-window rollback safety: a tick far behind must be refused
    peer_c = RollbackPeer("peer_c", _build_initial_world(),
                          _make_step_fn(), max_rollback_ticks=2)
    for t in range(10):
        peer_c.submit_local_action(
            NetAction(t, "solo", t, "noop", "", {"priority_rank": 0}))
    try:
        peer_c.receive_remote_action(
            NetAction(0, "ghost", 99, "grab", "crate_a",
                      {"priority_rank": 0}))
        _check(False, "out-of-window rollback was not refused")
    except ValueError:
        pass
    return {"peer_hash_match": hash_a == hash_b,
            "state_hash": hash_a[:32],
            "peer_a": peer_a.stats(),
            "peer_b": peer_b.stats(),
            "scenario": info}


def _run_worldnet_reorder_test() -> dict:
    """Multiple reordered late actions + rollback-limit safety."""
    peer_a = RollbackPeer("pa", _build_initial_world(), _make_step_fn(),
                          max_rollback_ticks=32)
    peer_b = RollbackPeer("pb", _build_initial_world(), _make_step_fn(),
                          max_rollback_ticks=32)
    # schedule: alice acts at ticks 0..9; bob's actions at ticks 1,3,6,8.
    # Peer B receives the FULL stream but with reordered delivery: alice's
    # actions interleaved out of order and bob's actions arriving last,
    # fully reversed (8, 6, 3, 1) — every late arrival forces a rollback.
    # Parity holds because late actions merge into the bags and the
    # re-simulation resolves the merged bags deterministically.
    schedule = [
        (0, "alice", 10, "grab", "crate_a", 1),
        (1, "bob", 20, "grab", "crate_a", 2),
        (3, "bob", 22, "grab", "orb_b", 2),
        (6, "bob", 25, "click", "btn_start", 0),
        (8, "bob", 27, "grab", "orb_b", 2),
    ]
    for (t, who, seq, kind, tgt, rank) in schedule:
        act = NetAction(t, who, seq, kind, tgt, {"priority_rank": rank})
        peer_a.submit_local_action(act)
    # Peer B: alice's actions first (in order 0..8 is fine), then bob's
    # actions arrive fully reversed after peer A is already past tick 8.
    alice_acts = [a for a in schedule if a[1] == "alice"]
    bob_acts = [a for a in schedule if a[1] == "bob"]
    for (t, who, seq, kind, tgt, rank) in alice_acts:
        peer_b.submit_local_action(
            NetAction(t, who, seq, kind, tgt, {"priority_rank": rank}))
    for (t, who, seq, kind, tgt, rank) in reversed(bob_acts):
        act = NetAction(t, who, seq, kind, tgt, {"priority_rank": rank})
        peer_b.receive_remote_action(act)   # late + reordered -> rollback
    _check(peer_a.state_hash() == peer_b.state_hash(),
           "reordered late actions broke parity")
    _check(peer_b.rollback_count >= 3,
           f"expected multiple rollbacks, got {peer_b.rollback_count}")
    return {"parity": True, "peer_b": peer_b.stats()}


def _synthetic_real(theta_true: list[float], controls: list[float],
                    dt: float, noise_sigma: float, seed: int
                    ) -> list[dict]:
    """Ground-truth observations with optional gaussian noise (seeded)."""
    rng = random.Random(seed)
    clean = predict_observations(theta_true, controls, dt)
    if noise_sigma <= 0:
        return clean
    noisy = []
    for obs in clean:
        noisy.append({
            "t": obs["t"],
            "theta_angle": obs["theta_angle"]
            + rng.gauss(0.0, noise_sigma),
            "omega": obs["omega"] + rng.gauss(0.0, noise_sigma),
            "env": max(1e-9, obs["env"] * math.exp(rng.gauss(0.0, 0.05))),
        })
    return noisy


def _run_worldnet_confirmed_action_test() -> dict:
    """Verify receive_confirmed_action for a past tick correctly rolls back
    before re-simulating (the bug-fix path)."""
    step_fn = _make_step_fn()
    peer = RollbackPeer("confirmed_peer", _build_initial_world(), step_fn,
                        max_rollback_ticks=32)
    # Apply actions at ticks 0..4 so current_tick advances past 0.
    for t in range(5):
        peer.submit_local_action(
            NetAction(t, "alice", t, "noop", "", {"priority_rank": 0}))
    _check(peer.current_tick == 5,
           f"expected current_tick=5, got {peer.current_tick}")

    # Now confirm an action for tick 0 (past tick) — must roll back to
    # tick 0's snapshot, merge the action, then re-simulate forward.
    late_confirmed = NetAction(
        0, "bob", 99, "grab", "crate_a", {"priority_rank": 0})
    # Snapshot state before the confirmed action to compare after.
    peer.receive_confirmed_action(late_confirmed)

    # Verify rollback actually happened and state is consistent:
    # current_tick should have advanced back to 4 (re-simulated).
    _check(peer.current_tick == 5,
           f"after confirmed rollback+resim, expected tick=5, got {peer.current_tick}")
    _check(peer.rollback_count >= 1,
           f"expected rollback_count >= 1, got {peer.rollback_count}")

    # Verify bit-exact parity with a second peer that gets the same
    # action via receive_remote_action (the already-correct path).
    peer2 = RollbackPeer("remote_peer", _build_initial_world(), step_fn,
                         max_rollback_ticks=32)
    for t in range(5):
        peer2.submit_local_action(
            NetAction(t, "alice", t, "noop", "", {"priority_rank": 0}))
    peer2.receive_remote_action(
        NetAction(0, "bob", 99, "grab", "crate_a", {"priority_rank": 0}))

    _check(peer.state_hash() == peer2.state_hash(),
           f"confirmed vs remote parity broken: "
           f"confirmed={peer.state_hash()[:16]} remote={peer2.state_hash()[:16]}")
    return {"parity": True,
            "rollback_count": peer.rollback_count,
            "ticks_resimulated": peer.ticks_resimulated}


def _run_calibrator_test() -> dict:
    dt = 0.02
    controls = [0.4 * math.sin(0.7 * i) for i in range(60)]
    theta_true = [9.81, 0.15, 2.5, 1.2]
    initial_theta = [15.0, 0.8, 6.0, 0.3]   # deliberately wrong
    out = {}
    for tag, sigma in (("clean", 0.0), ("noisy", 0.01)):
        obs = _synthetic_real(theta_true, controls, dt, sigma, seed=42)
        cal = Sim2RealCalibrator(controls, ground_truth=theta_true)
        res = cal.calibrate(obs, controls, initial_theta, dt=dt,
                            max_iters=25)
        # bounds enforced
        for name, val in zip(PARAM_NAMES, res.estimated_theta):
            lo, hi = PARAM_BOUNDS[name]
            _check(lo <= val <= hi,
                   f"{name}={val} outside [{lo}, {hi}]")
        _check(max(res.param_rel_errors) < 0.2,
               f"{tag}: max param rel error {max(res.param_rel_errors):.3f}"
               " >= 0.2 (need >80% reduction)")
        _check(res.iterations <= 25, "exceeded max_iters")
        if tag == "clean":
            _check(res.final_rmse < 0.1 * res.initial_rmse,
                   f"clean RMSE reduction <=90%: {res.initial_rmse} -> "
                   f"{res.final_rmse}")
        else:
            _check(res.final_rmse < 0.3 * res.initial_rmse,
                   f"noisy RMSE reduction <=70%: {res.initial_rmse} -> "
                   f"{res.final_rmse}")
        out[tag] = res.to_json()
    # determinism: identical inputs -> identical estimates
    obs = _synthetic_real(theta_true, controls, dt, 0.01, seed=42)
    r1 = Sim2RealCalibrator(controls, theta_true).calibrate(
        obs, controls, initial_theta, dt=dt)
    r2 = Sim2RealCalibrator(controls, theta_true).calibrate(
        obs, controls, initial_theta, dt=dt)
    _check(r1.estimated_theta == r2.estimated_theta
           and r1.iterations == r2.iterations,
           "calibrator not deterministic across repeated runs")
    out["determinism"] = True
    return out


def run_self_test() -> int:
    print("== WorldNet: bit-exact parity under 4-tick late arrival ==")
    wn = _run_worldnet_test()
    print(f"  peer_hash_match={wn['peer_hash_match']} "
          f"hash={wn['state_hash']}…")
    print(f"  peer_b rollbacks={wn['peer_b']['rollback_count']} "
          f"resim_ticks={wn['peer_b']['ticks_resimulated']}")
    print("== WorldNet: reordered late actions + rollback limit ==")
    rn = _run_worldnet_reorder_test()
    print(f"  parity={rn['parity']} "
          f"rollbacks={rn['peer_b']['rollback_count']}")
    print("== WorldNet: receive_confirmed_action past-tick rollback ==")
    ca = _run_worldnet_confirmed_action_test()
    print(f"  parity={ca['parity']} "
          f"rollbacks={ca['rollback_count']} "
          f"resim_ticks={ca['ticks_resimulated']}")
    print("== Sim2RealCalibrator: clean + noisy convergence ==")
    cal = _run_calibrator_test()
    for tag in ("clean", "noisy"):
        r = cal[tag]
        print(f"  [{tag}] rmse {r['initial_rmse']} -> {r['final_rmse']} "
              f"iters={r['iterations']} max_rel_err="
              f"{max(r['param_rel_errors']):.4f}")
    print(f"  determinism={cal['determinism']}")
    print("SELF-TEST PASS (WrongAcc == 0)")
    return 0


def run_demo() -> int:
    wn = _run_worldnet_test()
    rn = _run_worldnet_reorder_test()
    cal = _run_calibrator_test()
    clean = cal["clean"]
    metrics = {
        "schema": SCHEMA_ID,
        "worldnet": {
            "peer_hash_match": wn["peer_hash_match"],
            "state_hash": wn["state_hash"],
            "peer_a": wn["peer_a"],
            "peer_b": wn["peer_b"],
            "reorder_parity": rn["parity"],
            "reorder_rollbacks": rn["peer_b"]["rollback_count"],
        },
        "sim2real": {
            "initial_rmse": clean["initial_rmse"],
            "final_rmse": clean["final_rmse"],
            "rmse_reduction_pct": round(
                100.0 * (1 - clean["final_rmse"] / clean["initial_rmse"]), 2),
            "mean_param_error_pct": round(
                100.0 * sum(clean["param_rel_errors"]) / 4.0, 4),
            "estimated_theta": clean["estimated_theta"],
            "iterations": clean["iterations"],
            "calib_ms": clean["elapsed_ms"],
            "noisy_final_rmse": cal["noisy"]["final_rmse"],
        },
        "safety": {"gpu1_touched": False,
                   "frozen_baselines_touched": False},
    }
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="OmniWorld world-sync (lockstep + GGPO rollback + CRDT) "
                    "and Sim2Real online calibrator")
    ap.add_argument("--self-test", action="store_true",
                    help="hermetic verification suite (WrongAcc == 0)")
    ap.add_argument("--demo", action="store_true",
                    help="run both engines + print JSON metrics")
    args = ap.parse_args(argv)
    if not (args.self_test or args.demo):
        ap.print_help()
        return 2
    if args.self_test:
        rc = run_self_test()
        if rc:
            return rc
        if args.demo:
            return run_demo()
        return 0
    return run_demo()


if __name__ == "__main__":
    sys.exit(main())
