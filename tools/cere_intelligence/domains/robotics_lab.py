"""Robotics & control deep vertical domain lab (``domain_id="robotics"``).

Real, numerically rigorous solvers (stdlib + numpy only):

* planar 2/3-link forward kinematics, exact analytical 2-link IK (law of cosines),
  Levenberg-Marquardt damped-least-squares N-link IK with an exact Jacobian;
* 2D occupancy-grid A* (4/8-connected, strict no-corner-cutting) with an
  independent path verifier and a Dijkstra optimality oracle;
* discrete-time Kalman filter (Joseph-form covariance update);
* discrete-time LQR via iterated DARE, with residual / spectral-radius evidence;
* discrete PID step-response simulator on a 2nd-order mechanical plant (RK4);
* hard ``physical_actuation=False`` simulation-only safety guard;
* ``Robotics-Comp-10`` verification suite and deterministic SHA-256 export.

Nothing here requires ``/mnt/nas`` to be mounted: the UGREEN NAS root is only a
default *destination*; every writer accepts an override.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import numbers
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

try:  # parallel PR owns the SDK; import lazily and tolerate absence.
    from tools.cere_intelligence.domains import domain_sdk as _domain_sdk
except ImportError:  # pragma: no cover - depends on sibling PR
    _domain_sdk = None

DOMAIN_ID = "robotics"
SCHEMA_VERSION = "1.0"
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/robotics")
ET = ZoneInfo("America/New_York")
DOMAIN_SDK_AVAILABLE = _domain_sdk is not None
SQRT2 = math.sqrt(2.0)


def _now_et() -> str:
    return datetime.now(ET).isoformat()


# --------------------------------------------------------------------------- errors
class RoboticsError(Exception):
    """Base class for fail-closed robotics errors."""


class RoboticsInputError(RoboticsError, ValueError):
    """Invalid (non-finite, boolean, negative, malformed) input."""


class WorkspaceReachabilityError(RoboticsError):
    """Target is outside the reachable workspace / joint limits."""


class IKConvergenceError(RoboticsError):
    """Numerical IK did not converge to the requested tolerance."""


class PathPlanningError(RoboticsError):
    """Planner could not produce a path (fail-closed)."""


class KalmanError(RoboticsError):
    """Kalman filter numerical failure (e.g. innovation covariance not PD)."""


class LQRError(RoboticsError):
    """LQR design failure (non-convergence or unstable closed loop)."""


class PhysicalActuationGuardError(RoboticsError):
    """Physical actuation attempted without valid governance authorization."""


# ------------------------------------------------------------------- validation
def _real(x: Any, name: str, *, positive: bool = False, nonneg: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        raise RoboticsInputError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise RoboticsInputError(f"{name} must be finite, got {v}")
    if positive and v <= 0.0:
        raise RoboticsInputError(f"{name} must be > 0, got {v}")
    if nonneg and v < 0.0:
        raise RoboticsInputError(f"{name} must be >= 0, got {v}")
    return v


def _int(x: Any, name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Integral):
        raise RoboticsInputError(f"{name} must be an integer, got {type(x).__name__}")
    v = int(x)
    if minimum is not None and v < minimum:
        raise RoboticsInputError(f"{name} must be >= {minimum}, got {v}")
    return v


def _matrix(a: Any, name: str, shape: Optional[Tuple[int, ...]] = None, ndim: int = 2) -> np.ndarray:
    try:
        arr = np.asarray(a)
    except Exception as exc:  # noqa: BLE001
        raise RoboticsInputError(f"{name} is not array-like: {exc}") from exc
    if arr.dtype.kind not in "iuf":
        raise RoboticsInputError(f"{name} must be a real numeric array (no bool/complex/object)")
    arr = arr.astype(float)
    if arr.ndim != ndim:
        raise RoboticsInputError(f"{name} must be {ndim}-D, got {arr.ndim}-D")
    if shape is not None and arr.shape != shape:
        raise RoboticsInputError(f"{name} must have shape {shape}, got {arr.shape}")
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise RoboticsInputError(f"{name} must be non-empty and finite")
    return arr


def _is_symmetric(m: np.ndarray, tol: float = 1e-9) -> bool:
    return bool(np.max(np.abs(m - m.T)) <= tol * max(1.0, float(np.max(np.abs(m)))))


def _sym_psd(m: np.ndarray, name: str, *, positive_definite: bool) -> np.ndarray:
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise RoboticsInputError(f"{name} must be square")
    if not _is_symmetric(m):
        raise RoboticsInputError(f"{name} must be symmetric")
    s = 0.5 * (m + m.T)
    scale = max(1.0, float(np.max(np.abs(s))))
    lam_min = float(np.min(np.linalg.eigvalsh(s)))
    if positive_definite and lam_min <= 1e-12 * scale:
        raise RoboticsInputError(f"{name} must be positive definite (min eig {lam_min:.3e})")
    if not positive_definite and lam_min < -1e-9 * scale:
        raise RoboticsInputError(f"{name} must be positive semidefinite (min eig {lam_min:.3e})")
    return s


def _link_lengths(lengths: Sequence[Any]) -> Tuple[float, ...]:
    if isinstance(lengths, (str, bytes)) or not hasattr(lengths, "__len__") or len(lengths) < 1:
        raise RoboticsInputError("link_lengths must be a non-empty sequence")
    return tuple(_real(l, f"link_lengths[{i}]", positive=True) for i, l in enumerate(lengths))


def _joint_limits(limits: Optional[Sequence[Tuple[float, float]]], n: int) -> Optional[List[Tuple[float, float]]]:
    if limits is None:
        return None
    if len(limits) != n:
        raise RoboticsInputError(f"joint_limits must have {n} entries")
    out = []
    for i, pair in enumerate(limits):
        if len(pair) != 2:
            raise RoboticsInputError(f"joint_limits[{i}] must be (lo, hi)")
        lo = _real(pair[0], f"joint_limits[{i}].lo")
        hi = _real(pair[1], f"joint_limits[{i}].hi")
        if lo > hi:
            raise RoboticsInputError(f"joint_limits[{i}] has lo > hi")
        out.append((lo, hi))
    return out


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# ---------------------------------------------------------------- manifest/report
@dataclass(frozen=True)
class DomainManifest:
    domain_id: str
    title: str
    schema_version: str
    storage_root: str
    capabilities: Tuple[str, ...]
    safety: Dict[str, Any]
    domain_sdk_available: bool
    timestamp_et: str


@dataclass(frozen=True)
class CompTaskResult:
    name: str
    passed: bool
    metrics: Dict[str, Any]
    detail: str = ""


@dataclass(frozen=True)
class CompSuiteReport:
    suite_name: str
    domain_id: str
    tasks: Tuple[CompTaskResult, ...]
    passed_count: int
    total_count: int
    all_passed: bool
    timestamp_et: str

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=_json_default))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default, allow_nan=False)


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ====================================================================== kinematics
@dataclass(frozen=True)
class FKResult:
    x: float
    y: float
    phi: float
    joint_positions: Tuple[Tuple[float, float], ...]  # base, each joint, end effector
    link_lengths: Tuple[float, ...]
    joint_angles: Tuple[float, ...]


def fk_planar(link_lengths: Sequence[float], joint_angles: Sequence[float]) -> FKResult:
    """Forward kinematics of an N-link planar serial arm (relative joint angles)."""
    ls = _link_lengths(link_lengths)
    if isinstance(joint_angles, (str, bytes)) or len(joint_angles) != len(ls):
        raise RoboticsInputError("joint_angles length must match link_lengths")
    qs = tuple(_real(q, f"joint_angles[{i}]") for i, q in enumerate(joint_angles))
    x = y = cum = 0.0
    pts = [(0.0, 0.0)]
    for l, q in zip(ls, qs):
        cum += q
        x += l * math.cos(cum)
        y += l * math.sin(cum)
        pts.append((x, y))
    return FKResult(x, y, cum, tuple(pts), ls, qs)


def fk_2link(l1: float, l2: float, q1: float, q2: float) -> FKResult:
    return fk_planar((l1, l2), (q1, q2))


def fk_3link(l1: float, l2: float, l3: float, q1: float, q2: float, q3: float) -> FKResult:
    return fk_planar((l1, l2, l3), (q1, q2, q3))


@dataclass(frozen=True)
class IKResult:
    reachable: bool
    converged: bool
    joint_angles: Tuple[float, ...]
    position_error: float
    orientation_error: Optional[float]
    iterations: int
    method: str
    reason: str
    elbow: Optional[str] = None
    best_effort_angles: Tuple[float, ...] = ()


def _fit_into_limits(q: float, lo: float, hi: float, slack: float = 1e-12) -> Optional[float]:
    for k in range(-3, 4):
        c = q + 2.0 * math.pi * k
        if lo - slack <= c <= hi + slack:
            return min(max(c, lo), hi)
    return None


def _unreachable(method: str, reason: str, err: float, elbow: Optional[str], strict: bool) -> IKResult:
    if strict:
        raise WorkspaceReachabilityError(reason)
    return IKResult(False, False, (), err, None, 0, method, reason, elbow)


def ik_2link_analytical(
    x: float,
    y: float,
    l1: float,
    l2: float,
    elbow: str = "up",
    joint_limits: Optional[Sequence[Tuple[float, float]]] = None,
    tol: float = 1e-9,
    fail_closed: bool = False,
) -> IKResult:
    """Exact law-of-cosines 2-link IK. ``elbow="up"`` has q2 <= 0, ``"down"`` q2 >= 0."""
    x = _real(x, "x")
    y = _real(y, "y")
    l1 = _real(l1, "l1", positive=True)
    l2 = _real(l2, "l2", positive=True)
    tol = _real(tol, "tol", nonneg=True)
    if elbow not in ("up", "down"):
        raise RoboticsInputError("elbow must be 'up' or 'down'")
    limits = _joint_limits(joint_limits, 2)
    r2 = x * x + y * y
    r = math.sqrt(r2)
    if not (abs(l1 - l2) - tol <= r <= l1 + l2 + tol):
        return _unreachable(
            "analytical-2link",
            f"target radius {r:.6g} outside annulus [{abs(l1 - l2):.6g}, {l1 + l2:.6g}]",
            max(abs(l1 - l2) - r, r - (l1 + l2), 0.0),
            elbow,
            fail_closed,
        )
    c2 = (r2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    c2 = min(1.0, max(-1.0, c2))
    q2 = math.acos(c2) * (1.0 if elbow == "down" else -1.0)
    q1 = math.atan2(y, x) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    q1, q2 = _wrap_pi(q1), _wrap_pi(q2)
    if q2 == -math.pi:
        q2 = math.pi if elbow == "down" else q2
    if limits is not None:
        fitted = [_fit_into_limits(q, lo, hi) for q, (lo, hi) in zip((q1, q2), limits)]
        if any(f is None for f in fitted):
            return _unreachable("analytical-2link", "joint limits exclude this elbow solution", 0.0, elbow, fail_closed)
        q1, q2 = fitted  # type: ignore[assignment]
    fk = fk_2link(l1, l2, q1, q2)
    err = math.hypot(fk.x - x, fk.y - y)
    ok = err <= max(tol, 1e-9)
    return IKResult(True, ok, (q1, q2) if ok else (), err, None, 1, "analytical-2link",
                    "ok" if ok else "residual above tolerance", elbow)


def _jacobian(ls: Sequence[float], q: np.ndarray, with_phi: bool) -> np.ndarray:
    n = len(ls)
    cum = np.cumsum(q)
    rows = 3 if with_phi else 2
    J = np.zeros((rows, n))
    for i in range(n):
        for k in range(i, n):
            J[0, i] -= ls[k] * math.sin(cum[k])
            J[1, i] += ls[k] * math.cos(cum[k])
        if with_phi:
            J[2, i] = 1.0
    return J


def _pose_error(ls, q, target, phi):
    fk = fk_planar(ls, q)
    e = [target[0] - fk.x, target[1] - fk.y]
    if phi is not None:
        e.append(_wrap_pi(phi - fk.phi))
    return np.array(e)


def _lm_run(ls, q0, target, phi, limits, tol, max_iter, lam0):
    n = len(ls)
    lo = np.array([l for l, _ in limits]) if limits else None
    hi = np.array([h for _, h in limits]) if limits else None

    def clip(v):
        return np.minimum(np.maximum(v, lo), hi) if limits else v

    q = clip(np.array(q0, dtype=float))
    e = _pose_error(ls, q, target, phi)
    lam = lam0
    it = 0
    for it in range(max_iter):
        if float(np.max(np.abs(e))) <= tol * 0.5:
            break
        J = _jacobian(ls, q, phi is not None)
        JJt = J @ J.T
        try:
            dq = J.T @ np.linalg.solve(JJt + (lam ** 2) * np.eye(J.shape[0]), e)
        except np.linalg.LinAlgError:
            lam = min(lam * 4.0, 1e3)
            continue
        nrm = float(np.linalg.norm(dq))
        if nrm > 1.0:
            dq = dq / nrm
        qn = clip(q + dq)
        en = _pose_error(ls, qn, target, phi)
        if float(np.linalg.norm(en)) < float(np.linalg.norm(e)):
            q, e = qn, en
            lam = max(lam * 0.5, 1e-8)
        else:
            lam = min(lam * 4.0, 1e3)
            if lam >= 1e3:
                break
    return q, e, it + 1


def ik_dls_numerical(
    link_lengths: Sequence[float],
    target_xy: Sequence[float],
    target_phi: Optional[float] = None,
    initial_angles: Optional[Sequence[float]] = None,
    joint_limits: Optional[Sequence[Tuple[float, float]]] = None,
    tol: float = 1e-9,
    max_iter: int = 300,
    lambda_init: float = 1e-2,
    restarts: int = 12,
    fail_closed: bool = False,
) -> IKResult:
    """Damped-least-squares / Levenberg-Marquardt IK for N-link planar arms.

    ``dq = J^T (J J^T + lambda^2 I)^-1 e`` with an exact analytical Jacobian,
    adaptive ``lambda`` and projection onto joint limits.
    """
    ls = _link_lengths(link_lengths)
    n = len(ls)
    if len(target_xy) != 2:
        raise RoboticsInputError("target_xy must be (x, y)")
    tx = _real(target_xy[0], "target_x")
    ty = _real(target_xy[1], "target_y")
    phi = None if target_phi is None else _real(target_phi, "target_phi")
    if phi is not None and n < 3:
        raise RoboticsInputError("target_phi requires an arm with >= 3 links")
    tol = _real(tol, "tol", positive=True)
    lam0 = _real(lambda_init, "lambda_init", positive=True)
    max_iter = _int(max_iter, "max_iter", minimum=1)
    restarts = _int(restarts, "restarts", minimum=0)
    limits = _joint_limits(joint_limits, n)
    if initial_angles is not None:
        if len(initial_angles) != n:
            raise RoboticsInputError("initial_angles length must match link_lengths")
        init = [_real(a, f"initial_angles[{i}]") for i, a in enumerate(initial_angles)]
    else:
        init = [0.4 * (1 if i % 2 == 0 else -1) + 0.1 * i for i in range(n)]

    # workspace reachability pre-check (wrist reachability for pose IK)
    if phi is not None:
        wx, wy = tx - ls[-1] * math.cos(phi), ty - ls[-1] * math.sin(phi)
        eff = ls[:-1]
    else:
        wx, wy, eff = tx, ty, ls
    wr = math.hypot(wx, wy)
    max_reach = sum(eff)
    min_reach = max(0.0, 2.0 * max(eff) - sum(eff))
    if not (min_reach - tol <= wr <= max_reach + tol):
        return _unreachable("dls-lm", f"target outside workspace (wrist radius {wr:.6g} not in "
                            f"[{min_reach:.6g}, {max_reach:.6g}])", max(min_reach - wr, wr - max_reach), None, fail_closed)

    rng = np.random.default_rng(20240607)
    starts = [np.array(init)]
    for _ in range(restarts):
        if limits:
            starts.append(np.array([rng.uniform(lo, hi) for lo, hi in limits]))
        else:
            starts.append(rng.uniform(-math.pi, math.pi, size=n))
    best = None
    total_iters = 0
    for q0 in starts:
        q, e, its = _lm_run(ls, q0, (tx, ty), phi, limits, tol, max_iter, lam0)
        total_iters += its
        score = float(np.linalg.norm(e))
        if best is None or score < best[0]:
            best = (score, q, e)
        if float(np.hypot(e[0], e[1])) <= tol and (phi is None or abs(e[2]) <= tol):
            break
    assert best is not None
    _, q, _ = best
    if limits is None:
        q = np.array([_wrap_pi(float(v)) for v in q])
    fk = fk_planar(ls, q)
    pos_err = math.hypot(fk.x - tx, fk.y - ty)
    phi_err = abs(_wrap_pi(phi - fk.phi)) if phi is not None else None
    in_limits = limits is None or all(lo - 1e-12 <= v <= hi + 1e-12 for v, (lo, hi) in zip(q, limits))
    ok = pos_err <= tol and (phi_err is None or phi_err <= tol) and in_limits
    if not ok and fail_closed:
        raise IKConvergenceError(f"DLS IK did not converge (pos_err={pos_err:.3e})")
    return IKResult(True, ok, tuple(float(v) for v in q) if ok else (), pos_err, phi_err, total_iters,
                    "dls-lm", "ok" if ok else "did not converge within tolerance/joint limits",
                    None, tuple(float(v) for v in q))


# ============================================================================ A*
@dataclass(frozen=True)
class PathResult:
    found: bool
    path: Tuple[Tuple[int, int], ...]
    cost: float
    expanded: int
    connectivity: int
    reason: str


@dataclass(frozen=True)
class PathVerification:
    valid: bool
    reasons: Tuple[str, ...]
    length: float
    optimal: Optional[bool]
    optimal_cost: Optional[float]


def _grid(grid: Any) -> np.ndarray:
    arr = np.asarray(grid)
    if arr.ndim != 2 or arr.size == 0:
        raise RoboticsInputError("grid must be a non-empty 2-D array")
    if arr.dtype.kind not in "biu":
        raise RoboticsInputError("grid must contain 0/1 (or bool) cells")
    a = arr.astype(int)
    if not np.all((a == 0) | (a == 1)):
        raise RoboticsInputError("grid cells must be 0 (free) or 1 (obstacle)")
    return a


def _cell(c: Any, name: str) -> Tuple[int, int]:
    if isinstance(c, (str, bytes)) or len(c) != 2:
        raise RoboticsInputError(f"{name} must be (row, col)")
    return (_int(c[0], f"{name}[0]"), _int(c[1], f"{name}[1]"))


def _conn(connectivity: int) -> int:
    if isinstance(connectivity, bool) or connectivity not in (4, 8):
        raise RoboticsInputError("connectivity must be 4 or 8")
    return int(connectivity)


def _heuristic(a: Tuple[int, int], b: Tuple[int, int], conn: int) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    if conn == 4:
        return float(dr + dc)
    return float(dr + dc) + (SQRT2 - 2.0) * min(dr, dc)


_MOVES4 = ((-1, 0), (0, -1), (0, 1), (1, 0))
_MOVES8 = _MOVES4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _neighbors(grid: np.ndarray, cur: Tuple[int, int], conn: int):
    rows, cols = grid.shape
    for dr, dc in (_MOVES4 if conn == 4 else _MOVES8):
        r, c = cur[0] + dr, cur[1] + dc
        if not (0 <= r < rows and 0 <= c < cols) or grid[r, c] == 1:
            continue
        if dr != 0 and dc != 0:  # strict: both orthogonal cells must be free
            if grid[cur[0] + dr, cur[1]] == 1 or grid[cur[0], cur[1] + dc] == 1:
                continue
            yield (r, c), SQRT2
        else:
            yield (r, c), 1.0


def _check_endpoints(grid, start, goal) -> Optional[str]:
    rows, cols = grid.shape
    for nm, (r, c) in (("start", start), ("goal", goal)):
        if not (0 <= r < rows and 0 <= c < cols):
            return f"{nm} out of bounds"
        if grid[r, c] == 1:
            return f"{nm} is blocked"
    return None


def astar_plan(grid: Any, start: Sequence[int], goal: Sequence[int], connectivity: int = 4) -> PathResult:
    """Deterministic A*; heap key ``(f, h, row, col)`` breaks ties reproducibly."""
    g = _grid(grid)
    s, t = _cell(start, "start"), _cell(goal, "goal")
    conn = _conn(connectivity)
    bad = _check_endpoints(g, s, t)
    if bad:
        return PathResult(False, (), math.inf, 0, conn, bad)
    gscore = {s: 0.0}
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    heap = [(_heuristic(s, t, conn), _heuristic(s, t, conn), s[0], s[1])]
    closed = set()
    expanded = 0
    while heap:
        _, _, r, c = heapq.heappop(heap)
        cur = (r, c)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if cur == t:
            path = [cur]
            while path[-1] != s:
                path.append(parent[path[-1]])
            path.reverse()
            return PathResult(True, tuple(path), gscore[cur], expanded, conn, "ok")
        for nb, step in _neighbors(g, cur, conn):
            ng = gscore[cur] + step
            if nb in closed or ng >= gscore.get(nb, math.inf) - 1e-12:
                continue
            gscore[nb] = ng
            parent[nb] = cur
            h = _heuristic(nb, t, conn)
            heapq.heappush(heap, (ng + h, h, nb[0], nb[1]))
    return PathResult(False, (), math.inf, expanded, conn, "goal unreachable")


def dijkstra_cost(grid: Any, start: Sequence[int], goal: Sequence[int], connectivity: int = 4) -> float:
    """Heuristic-free exact shortest path cost (``inf`` if unreachable)."""
    g = _grid(grid)
    s, t = _cell(start, "start"), _cell(goal, "goal")
    conn = _conn(connectivity)
    if _check_endpoints(g, s, t):
        return math.inf
    dist = {s: 0.0}
    heap = [(0.0, s)]
    while heap:
        d, cur = heapq.heappop(heap)
        if d > dist.get(cur, math.inf):
            continue
        if cur == t:
            return d
        for nb, step in _neighbors(g, cur, conn):
            nd = d + step
            if nd < dist.get(nb, math.inf) - 1e-12:
                dist[nb] = nd
                heapq.heappush(heap, (nd, nb))
    return math.inf


def verify_path_optimal(grid: Any, path: Sequence[Sequence[int]], start: Sequence[int],
                        goal: Sequence[int], connectivity: int = 4, tol: float = 1e-9) -> bool:
    ver = verify_path_collision_free(grid, path, start, goal, connectivity)
    if not ver.valid:
        return False
    return ver.length <= dijkstra_cost(grid, start, goal, connectivity) + tol


def verify_path_collision_free(
    grid: Any,
    path: Sequence[Sequence[int]],
    start: Sequence[int],
    goal: Sequence[int],
    connectivity: int = 4,
    expected_length: Optional[float] = None,
    check_optimal: bool = False,
    tol: float = 1e-9,
) -> PathVerification:
    """Independent verification of bounds, endpoints, adjacency, obstacles, corner cutting, length."""
    g = _grid(grid)
    s, t = _cell(start, "start"), _cell(goal, "goal")
    conn = _conn(connectivity)
    reasons: List[str] = []
    if len(path) == 0:
        return PathVerification(False, ("empty path",), math.inf, None, None)
    cells = [_cell(p, f"path[{i}]") for i, p in enumerate(path)]
    rows, cols = g.shape
    if cells[0] != s:
        reasons.append("path does not begin at start")
    if cells[-1] != t:
        reasons.append("path does not end at goal")
    for i, (r, c) in enumerate(cells):
        if not (0 <= r < rows and 0 <= c < cols):
            reasons.append(f"cell {i} out of bounds")
        elif g[r, c] == 1:
            reasons.append(f"cell {i} collides with obstacle")
    length = 0.0
    if not reasons:
        for i in range(1, len(cells)):
            dr, dc = cells[i][0] - cells[i - 1][0], cells[i][1] - cells[i - 1][1]
            if max(abs(dr), abs(dc)) != 1 or (conn == 4 and abs(dr) + abs(dc) != 1):
                reasons.append(f"step {i} is not an adjacent {conn}-connected move")
                continue
            if dr != 0 and dc != 0:
                a, b = cells[i - 1]
                if g[a + dr, b] == 1 or g[a, b + dc] == 1:
                    reasons.append(f"step {i} cuts a corner")
                length += SQRT2
            else:
                length += 1.0
    if expected_length is not None and not reasons and abs(length - float(expected_length)) > tol:
        reasons.append(f"path length {length:.12g} != expected {float(expected_length):.12g}")
    optimal: Optional[bool] = None
    opt_cost: Optional[float] = None
    if check_optimal and not reasons:
        opt_cost = dijkstra_cost(g, s, t, conn)
        optimal = length <= opt_cost + tol
        if not optimal:
            reasons.append(f"path is not optimal ({length:.12g} > {opt_cost:.12g})")
    return PathVerification(not reasons, tuple(reasons), length if not reasons else math.inf, optimal, opt_cost)


# ================================================================ Kalman filter
class DiscreteKalmanFilter:
    """Linear discrete Kalman filter with Joseph-form covariance update."""

    def __init__(self, F: Any, H: Any, Q: Any, R: Any, x0: Any, P0: Any, B: Any = None) -> None:
        F = _matrix(F, "F")
        n = F.shape[0]
        if F.shape != (n, n):
            raise RoboticsInputError("F must be square")
        H = _matrix(H, "H")
        if H.shape[1] != n:
            raise RoboticsInputError("H must have n columns")
        m = H.shape[0]
        self.F, self.H = F, H
        self.Q = _sym_psd(_matrix(Q, "Q", (n, n)), "Q", positive_definite=False)
        self.R = _sym_psd(_matrix(R, "R", (m, m)), "R", positive_definite=True)
        self.x = _matrix(x0, "x0", (n,), ndim=1).copy()
        self.P = _sym_psd(_matrix(P0, "P0", (n, n)), "P0", positive_definite=False)
        self.B = None if B is None else _matrix(B, "B")
        if self.B is not None and self.B.shape[0] != n:
            raise RoboticsInputError("B must have n rows")
        self.n, self.m = n, m
        self.last_nis: Optional[float] = None

    def predict(self, u: Any = None) -> Tuple[np.ndarray, np.ndarray]:
        x = self.F @ self.x
        if u is not None:
            if self.B is None:
                raise RoboticsInputError("control input given but B is None")
            uu = _matrix(u, "u", (self.B.shape[1],), ndim=1)
            x = x + self.B @ uu
        P = self.F @ self.P @ self.F.T + self.Q
        self.x, self.P = x, 0.5 * (P + P.T)
        return self.x, self.P

    def update(self, z: Any) -> Tuple[np.ndarray, np.ndarray]:
        z = _matrix(z, "z", (self.m,), ndim=1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        S = 0.5 * (S + S.T)
        try:
            np.linalg.cholesky(S)  # fail closed if S not positive definite
            K = np.linalg.solve(S, self.H @ self.P).T  # P H^T S^-1 (S symmetric)
            self.last_nis = float(y @ np.linalg.solve(S, y))
        except np.linalg.LinAlgError as exc:
            raise KalmanError("innovation covariance S is not positive definite") from exc
        I_KH = np.eye(self.n) - K @ self.H
        P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T  # Joseph form
        self.P = 0.5 * (P + P.T)
        self.x = self.x + K @ y
        return self.x, self.P

    def covariance_min_eigenvalue(self) -> float:
        return float(np.min(np.linalg.eigvalsh(self.P)))

    def is_covariance_psd(self, tol: float = 1e-12) -> bool:
        return _is_symmetric(self.P, 1e-12) and self.covariance_min_eigenvalue() >= -tol


# ==================================================================== LQR
@dataclass(frozen=True)
class LQRResult:
    K: np.ndarray
    P: np.ndarray
    closed_loop_matrix: np.ndarray
    closed_loop_eigenvalues: np.ndarray
    spectral_radius: float
    dare_residual: float
    is_stable: bool
    converged: bool
    iterations: int


def dare_residual(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, P: np.ndarray) -> float:
    G = R + B.T @ P @ B
    rhs = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(G, B.T @ P @ A)
    return float(np.max(np.abs(rhs - P)))


def solve_discrete_lqr(A: Any, B: Any, Q: Any, R: Any, max_iter: int = 200000, tol: float = 1e-13,
                       fail_closed: bool = True) -> LQRResult:
    """Iterated DARE solution ``P_{k+1} = Q + A'PA - A'PB (R + B'PB)^-1 B'PA``."""
    A = _matrix(A, "A")
    n = A.shape[0]
    if A.shape != (n, n):
        raise RoboticsInputError("A must be square")
    B = _matrix(B, "B")
    if B.shape[0] != n:
        raise RoboticsInputError("B must have n rows")
    k = B.shape[1]
    Qm = _sym_psd(_matrix(Q, "Q", (n, n)), "Q", positive_definite=False)
    Rm = _sym_psd(_matrix(R, "R", (k, k)), "R", positive_definite=True)
    max_iter = _int(max_iter, "max_iter", minimum=1)
    tol = _real(tol, "tol", positive=True)
    P = Qm.copy()
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        G = Rm + B.T @ P @ B
        Pn = Qm + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(G, B.T @ P @ A)
        Pn = 0.5 * (Pn + Pn.T)
        if not np.all(np.isfinite(Pn)) or float(np.max(np.abs(Pn))) > 1e15:
            break
        delta = float(np.max(np.abs(Pn - P)))
        P = Pn
        if delta <= tol * max(1.0, float(np.max(np.abs(P)))):
            converged = True
            break
    if not converged:
        if fail_closed:
            raise LQRError("DARE iteration did not converge (system not stabilizable or max_iter hit)")
        zeros = np.zeros((k, n))
        return LQRResult(zeros, P, A, np.linalg.eigvals(A), float(np.max(np.abs(np.linalg.eigvals(A)))),
                         math.inf, False, False, it)
    K = np.linalg.solve(Rm + B.T @ P @ B, B.T @ P @ A)
    Acl = A - B @ K
    eig = np.linalg.eigvals(Acl)
    rho = float(np.max(np.abs(eig)))
    res = dare_residual(A, B, Qm, Rm, P)
    stable = rho < 1.0
    if not stable and fail_closed:
        raise LQRError(f"closed loop unstable (spectral radius {rho:.6g})")
    return LQRResult(K, P, Acl, eig, rho, res, stable, True, it)


# ===================================================================== PID
@dataclass(frozen=True)
class PIDResult:
    time: np.ndarray
    output: np.ndarray
    control: np.ndarray
    setpoint: float
    rise_time: Optional[float]
    overshoot_pct: float
    settling_time: Optional[float]
    settled: bool
    steady_state_error: float
    final_value: float
    peak_value: float


def simulate_pid_step(
    kp: float, ki: float, kd: float,
    m: float = 1.0, c: float = 2.0, k: float = 1.0,
    dt: float = 0.001, t_final: float = 10.0, setpoint: float = 1.0,
    u_min: float = -math.inf, u_max: float = math.inf,
    integral_limit: float = math.inf,
    derivative_on: str = "measurement",
    settle_band: float = 0.02,
) -> PIDResult:
    """Discrete PID on ``m x'' + c x' + k x = u`` (RK4, zero-order-hold control)."""
    kp, ki, kd = (_real(v, n, nonneg=True) for v, n in ((kp, "kp"), (ki, "ki"), (kd, "kd")))
    m = _real(m, "m", positive=True)
    c = _real(c, "c", nonneg=True)
    k = _real(k, "k", nonneg=True)
    dt = _real(dt, "dt", positive=True)
    t_final = _real(t_final, "t_final", positive=True)
    r = _real(setpoint, "setpoint")
    if r == 0.0:
        raise RoboticsInputError("setpoint must be non-zero")
    for nm, v in (("u_min", u_min), ("u_max", u_max), ("integral_limit", integral_limit)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real) or math.isnan(float(v)):
            raise RoboticsInputError(f"{nm} must be a real number (inf allowed)")
    u_min, u_max, ilim = float(u_min), float(u_max), float(integral_limit)
    if u_min >= u_max or ilim <= 0.0:
        raise RoboticsInputError("require u_min < u_max and integral_limit > 0")
    if derivative_on not in ("measurement", "error"):
        raise RoboticsInputError("derivative_on must be 'measurement' or 'error'")
    band = _real(settle_band, "settle_band", positive=True)
    n = int(round(t_final / dt))
    if n < 2 or n > 5_000_000:
        raise RoboticsInputError("t_final/dt must be within [2, 5e6]")

    def f(s: np.ndarray, u: float) -> np.ndarray:
        return np.array([s[1], (u - c * s[1] - k * s[0]) / m])

    s = np.zeros(2)
    integ = 0.0
    prev_meas = 0.0
    prev_err = r
    y = np.empty(n + 1)
    u_hist = np.empty(n + 1)
    for i in range(n + 1):
        meas = s[0]
        err = r - meas
        if i == 0:
            d = 0.0
        elif derivative_on == "measurement":
            d = -(meas - prev_meas) / dt
        else:
            d = (err - prev_err) / dt
        integ_try = min(max(integ + err * dt, -ilim), ilim)
        u_unsat = kp * err + ki * integ_try + kd * d
        u = min(max(u_unsat, u_min), u_max)
        pushing = u != u_unsat and err * u_unsat > 0.0
        if not pushing:
            integ = integ_try
        y[i], u_hist[i] = meas, u
        prev_meas, prev_err = meas, err
        k1 = f(s, u)
        k2 = f(s + 0.5 * dt * k1, u)
        k3 = f(s + 0.5 * dt * k2, u)
        k4 = f(s + dt * k3, u)
        s = s + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        if not np.all(np.isfinite(s)) or float(np.max(np.abs(s))) > 1e12:
            raise RoboticsError("PID simulation diverged")
    t = np.arange(n + 1) * dt
    yn = y / r
    peak = float(np.max(y)) if r > 0 else float(np.min(y))
    overshoot = max(0.0, float(np.max(yn)) - 1.0) * 100.0

    def crossing(level: float) -> Optional[float]:
        idx = np.flatnonzero(yn >= level)
        if idx.size == 0:
            return None
        j = int(idx[0])
        if j == 0:
            return 0.0
        y0, y1 = yn[j - 1], yn[j]
        return float(t[j - 1] + (level - y0) / (y1 - y0) * dt)

    t10, t90 = crossing(0.1), crossing(0.9)
    rise = None if (t10 is None or t90 is None) else t90 - t10
    outside = np.flatnonzero(np.abs(yn - 1.0) > band)
    if outside.size == 0:
        settle: Optional[float] = 0.0
    elif int(outside[-1]) >= n:
        settle = None
    else:
        settle = float(t[int(outside[-1]) + 1])
    return PIDResult(t, y, u_hist, r, rise, overshoot, settle, settle is not None,
                     float(r - y[-1]), float(y[-1]), peak)


# ========================================================== governance + guard
@dataclass(frozen=True)
class GovernanceAuthorization:
    """Structural governance token; the real gate is the external approval ticket."""

    authorizer: str
    ticket_id: str
    scope: str
    expires_at_et: str
    digest: str

    @staticmethod
    def _digest(authorizer: str, ticket_id: str, scope: str, expires_at_et: str) -> str:
        return hashlib.sha256(f"{authorizer}|{ticket_id}|{scope}|{expires_at_et}".encode()).hexdigest()

    @classmethod
    def build(cls, authorizer: str, ticket_id: str, scope: str, expires_at_et: str) -> "GovernanceAuthorization":
        return cls(authorizer, ticket_id, scope, expires_at_et, cls._digest(authorizer, ticket_id, scope, expires_at_et))

    def validate(self, required_scope: str) -> None:
        for nm in ("authorizer", "ticket_id", "scope", "expires_at_et", "digest"):
            v = getattr(self, nm)
            if not isinstance(v, str) or not v.strip():
                raise PhysicalActuationGuardError(f"authorization field {nm!r} missing")
        if self.digest != self._digest(self.authorizer, self.ticket_id, self.scope, self.expires_at_et):
            raise PhysicalActuationGuardError("authorization digest mismatch")
        if self.scope != required_scope:
            raise PhysicalActuationGuardError(f"authorization scope {self.scope!r} != {required_scope!r}")
        try:
            exp = datetime.fromisoformat(self.expires_at_et)
        except ValueError as exc:
            raise PhysicalActuationGuardError("authorization expiry is not ISO-8601") from exc
        if exp.tzinfo is None or exp <= datetime.now(ET):
            raise PhysicalActuationGuardError("authorization expired or timezone-naive")
        if "Z" in self.expires_at_et.upper() or exp.utcoffset() != exp.astimezone(ET).utcoffset():
            raise PhysicalActuationGuardError("authorization expiry must use an America/New_York (Eastern Time) offset")


@dataclass(frozen=True)
class ActuationReceipt:
    joint_index: int
    command: float
    dispatched: bool
    status: str
    timestamp_et: str


ACTUATION_SCOPE = "physical_actuation"


class RoboticsLab:
    """Simulation-only robotics lab; hardware actuation is guarded and off by default."""

    domain_id = DOMAIN_ID

    def __init__(
        self,
        physical_actuation: bool = False,
        governance_authorization: Optional[GovernanceAuthorization] = None,
        storage_root: Optional[Path] = None,
        actuator_sink: Optional[Callable[[int, float], None]] = None,
    ) -> None:
        if not isinstance(physical_actuation, bool):
            raise RoboticsInputError("physical_actuation must be a bool")
        self.storage_root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT
        self._authorization = governance_authorization
        self._actuator_sink = actuator_sink
        self.physical_actuation = False
        self.audit_log: List[ActuationReceipt] = []
        if physical_actuation:
            self.enable_physical_actuation(governance_authorization)

    def enable_physical_actuation(self, authorization: Optional[GovernanceAuthorization]) -> None:
        if authorization is None:
            raise PhysicalActuationGuardError("physical actuation requires governance authorization")
        authorization.validate(ACTUATION_SCOPE)
        self._authorization = authorization
        self.physical_actuation = True

    def command_actuator(self, joint_index: int, command: float) -> ActuationReceipt:
        if not self.physical_actuation or self._authorization is None:
            raise PhysicalActuationGuardError("physical_actuation=False: lab is simulation-only")
        self._authorization.validate(ACTUATION_SCOPE)  # re-check expiry on every command
        j = _int(joint_index, "joint_index", minimum=0)
        v = _real(command, "command")
        if self._actuator_sink is not None:
            self._actuator_sink(j, v)
            rec = ActuationReceipt(j, v, True, "dispatched", _now_et())
        else:
            rec = ActuationReceipt(j, v, False, "accepted_no_sink", _now_et())
        self.audit_log.append(rec)
        return rec

    # solver facade -------------------------------------------------------
    fk_2link = staticmethod(fk_2link)
    fk_3link = staticmethod(fk_3link)
    ik_2link_analytical = staticmethod(ik_2link_analytical)
    ik_dls_numerical = staticmethod(ik_dls_numerical)
    astar_plan = staticmethod(astar_plan)
    verify_path_collision_free = staticmethod(verify_path_collision_free)
    solve_discrete_lqr = staticmethod(solve_discrete_lqr)
    simulate_pid_step = staticmethod(simulate_pid_step)

    def manifest(self) -> DomainManifest:
        return DomainManifest(
            DOMAIN_ID, "Robotics & Control Lab", SCHEMA_VERSION, str(self.storage_root), CAPABILITIES,
            {"physical_actuation": self.physical_actuation, "simulation_only": not self.physical_actuation},
            DOMAIN_SDK_AVAILABLE, _now_et(),
        )

    def run_comp_suite(self) -> CompSuiteReport:
        return run_robotics_comp_10()

    def export_horizontal_knowledge(self, output_path: Optional[Path] = None) -> Dict[str, Any]:
        return export_horizontal_knowledge(output_path)


CAPABILITIES: Tuple[str, ...] = (
    "fk_2link", "fk_3link", "ik_2link_analytical", "ik_dls_numerical", "astar_plan",
    "verify_path_collision_free", "DiscreteKalmanFilter", "solve_discrete_lqr", "simulate_pid_step",
    "physical_actuation_guard",
)


# ======================================================== Robotics-Comp-10 suite
def _task(name: str, fn: Callable[[], Tuple[bool, Dict[str, Any], str]]) -> CompTaskResult:
    try:
        ok, metrics, detail = fn()
    except Exception as exc:  # noqa: BLE001 - a crashing task is a failed task
        return CompTaskResult(name, False, {}, f"{type(exc).__name__}: {exc}")
    return CompTaskResult(name, bool(ok), metrics, detail)


_COMP_GRID = np.array([
    [0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 1, 0],
    [1, 1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0, 0],
])


def _t_fk() -> Tuple[bool, Dict[str, Any], str]:
    a = fk_2link(1.0, 1.0, math.pi / 2, -math.pi / 2)
    b = fk_3link(1.0, 1.0, 0.5, 0.0, math.pi / 2, math.pi / 2)
    e2 = math.hypot(a.x - 1.0, a.y - 1.0)
    # 3-link: q=(0, 90, 90): link1 -> (1,0); link2 up -> (1,1); link3 points -x -> (0.5,1)
    e3 = math.hypot(b.x - 0.5, b.y - 1.0)
    return max(e2, e3) < 1e-12 and abs(b.phi - math.pi) < 1e-12, {"err_2link": e2, "err_3link": e3}, "closed-form poses"


def _t_ik_analytic() -> Tuple[bool, Dict[str, Any], str]:
    worst = 0.0
    for elbow in ("up", "down"):
        for tgt in ((1.2, 0.7), (-0.4, 1.1), (0.3, -1.5)):
            r = ik_2link_analytical(tgt[0], tgt[1], 1.0, 1.0, elbow=elbow)
            fk = fk_2link(1.0, 1.0, *r.joint_angles)
            worst = max(worst, math.hypot(fk.x - tgt[0], fk.y - tgt[1]))
            if not r.converged:
                return False, {"worst": worst}, "analytic IK failed"
    return worst < 1e-9, {"worst_residual": worst}, "FK(IK) roundtrip"


def _t_ik_failclosed() -> Tuple[bool, Dict[str, Any], str]:
    far = ik_2link_analytical(3.0, 0.0, 1.0, 1.0)
    lim = ik_2link_analytical(1.2, 0.7, 1.0, 1.0, elbow="down", joint_limits=[(-3.0, 3.0), (-3.0, -0.1)])
    try:
        ik_2link_analytical(3.0, 0.0, 1.0, 1.0, fail_closed=True)
        raised = False
    except WorkspaceReachabilityError:
        raised = True
    ok = (not far.reachable) and (not lim.reachable) and raised and far.joint_angles == ()
    return ok, {"far_reachable": far.reachable, "limit_reachable": lim.reachable, "strict_raised": raised}, "fail-closed"


def _t_dls() -> Tuple[bool, Dict[str, Any], str]:
    target_q = (0.4, -0.7, 0.9)
    fk = fk_3link(1.0, 0.8, 0.5, *target_q)
    r = ik_dls_numerical((1.0, 0.8, 0.5), (fk.x, fk.y), target_phi=fk.phi)
    r2 = ik_dls_numerical((1.0, 1.0), (1.2, 0.7))
    ok = r.converged and r2.converged and r.position_error <= 1e-9 and (r.orientation_error or 0.0) <= 1e-9
    return ok, {"pos_err_3link": r.position_error, "pos_err_2link": r2.position_error}, "LM pose IK"


def _t_astar4() -> Tuple[bool, Dict[str, Any], str]:
    p = astar_plan(_COMP_GRID, (0, 0), (4, 5), 4)
    v = verify_path_collision_free(_COMP_GRID, p.path, (0, 0), (4, 5), 4, expected_length=p.cost, check_optimal=True)
    return p.found and v.valid and bool(v.optimal), {"cost": p.cost, "optimal_cost": v.optimal_cost}, "4-connected"


def _t_astar8() -> Tuple[bool, Dict[str, Any], str]:
    g = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    p = astar_plan(g, (0, 0), (2, 2), 8)
    v = verify_path_collision_free(g, p.path, (0, 0), (2, 2), 8, expected_length=p.cost, check_optimal=True)
    blocked = astar_plan(np.array([[0, 1], [1, 0]]), (0, 0), (1, 1), 8)  # diagonal squeeze must fail
    return p.found and v.valid and not blocked.found, {"cost": p.cost, "squeeze_blocked": not blocked.found}, "8-connected"


def _t_kalman() -> Tuple[bool, Dict[str, Any], str]:
    dt = 0.1
    kf = DiscreteKalmanFilter([[1, dt], [0, 1]], [[1, 0]], 1e-4 * np.eye(2), [[0.04]], [0, 0], np.eye(2))
    rng = np.random.default_rng(7)
    pos, vel = 0.0, 1.0
    for _ in range(200):
        pos += vel * dt
        kf.predict()
        kf.update([pos + rng.normal(0, 0.2)])
    err = abs(kf.x[1] - vel)
    return kf.is_covariance_psd() and err < 0.1, {"vel_err": float(err), "min_eig": kf.covariance_min_eigenvalue()}, "Joseph PSD"


def _t_lqr() -> Tuple[bool, Dict[str, Any], str]:
    A = [[1.0, 0.05], [0.4905, 1.0]]
    r = solve_discrete_lqr(A, [[0.0], [0.05]], np.eye(2), [[1.0]])
    open_rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    ok = r.is_stable and r.converged and r.dare_residual < 1e-9 and open_rho > 1.0
    return ok, {"open_loop_rho": open_rho, "closed_loop_rho": r.spectral_radius, "dare_residual": r.dare_residual}, "DARE"


def _t_pid() -> Tuple[bool, Dict[str, Any], str]:
    r = simulate_pid_step(20.0, 2.0, 8.0, dt=0.002, t_final=12.0)
    ok = abs(r.steady_state_error) < 1e-3 and r.settled and r.overshoot_pct < 10.0 and r.rise_time is not None
    return ok, {"sse": r.steady_state_error, "overshoot_pct": r.overshoot_pct, "rise_time": r.rise_time}, "step response"


def _t_guard() -> Tuple[bool, Dict[str, Any], str]:
    lab = RoboticsLab()
    blocked = []
    for fn in (lambda: lab.command_actuator(0, 0.1), lambda: RoboticsLab(physical_actuation=True)):
        try:
            fn()
            blocked.append(False)
        except PhysicalActuationGuardError:
            blocked.append(True)
    return all(blocked) and lab.physical_actuation is False, {"blocked": blocked}, "simulation-only"


def run_robotics_comp_10() -> CompSuiteReport:
    tasks = (
        _task("fk_closed_form_2link_3link", _t_fk),
        _task("ik_analytical_roundtrip_both_elbows", _t_ik_analytic),
        _task("ik_unreachable_and_joint_limit_fail_closed", _t_ik_failclosed),
        _task("ik_dls_3link_pose_and_2link", _t_dls),
        _task("astar_4conn_optimal_verified", _t_astar4),
        _task("astar_8conn_no_corner_cutting", _t_astar8),
        _task("kalman_joseph_psd_estimation", _t_kalman),
        _task("lqr_stabilizes_unstable_plant", _t_lqr),
        _task("pid_step_response_metrics", _t_pid),
        _task("physical_actuation_guard", _t_guard),
    )
    passed = sum(t.passed for t in tasks)
    return CompSuiteReport("Robotics-Comp-10", DOMAIN_ID, tasks, passed, len(tasks), passed == len(tasks), _now_et())


# ================================================================= export
def export_horizontal_knowledge(output_path: Optional[Path] = None) -> Dict[str, Any]:
    """Deterministic SHA-256-signed knowledge bundle; writes only if ``output_path`` is given."""
    suite = run_robotics_comp_10()
    payload = {
        "domain_id": DOMAIN_ID,
        "schema_version": SCHEMA_VERSION,
        "default_storage_root": str(DEFAULT_STORAGE_ROOT),
        "capabilities": list(CAPABILITIES),
        "invariants": {
            "ik_2link_analytical": "FK(IK(target)) residual < 1e-9; fail closed outside |l1-l2|<=r<=l1+l2",
            "ik_dls_numerical": "dq = J^T (J J^T + lambda^2 I)^-1 e with exact Jacobian",
            "astar_plan": "Manhattan (4) / Octile (8) admissible heuristics; no diagonal corner cutting",
            "kalman_joseph": "P = (I-KH) P (I-KH)^T + K R K^T, symmetrized",
            "dare": "P = Q + A'PA - A'PB (R+B'PB)^-1 B'PA; closed loop A - BK spectral radius < 1",
            "pid": "RK4 plant m x'' + c x' + k x = u with anti-windup and saturation",
        },
        "safety": {"physical_actuation_default": False, "simulation_only": True},
        "verification": {
            "suite_name": suite.suite_name,
            "passed": suite.passed_count,
            "total": suite.total_count,
            "tasks": [{"name": t.name, "passed": t.passed} for t in suite.tasks],
        },
    }
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    bundle = {
        "domain_id": DOMAIN_ID,
        "schema_version": SCHEMA_VERSION,
        "algorithm": "sha256-canonical-json",
        "sha256": digest,
        "payload": payload,
        "generated_at_et": _now_et(),
    }
    if output_path is not None:
        _atomic_write_text(Path(output_path), json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    return bundle
