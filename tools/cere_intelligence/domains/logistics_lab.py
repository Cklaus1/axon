"""Logistics & supply-chain deep vertical domain lab (``domain_id="logistics"``).

Real, numerically rigorous solvers (stdlib + numpy only):

* TSP (nearest neighbour + exhaustive deterministic 2-opt to a true 2-opt local
  optimum), CVRP (Clarke-Wright savings + per-route 2-opt) and an independent
  CVRP verifier that reports explicit violation reasons;
* inventory: EOQ, reorder point / safety stock (inverse normal CDF), and a
  multi-period ``(s, S)`` simulator with fill rate and bullwhip ratio;
* min-cost flow by successive shortest augmenting paths (Bellman-Ford on the
  residual network) with a no-negative-residual-cycle optimality certificate;
* Critical Path Method with Kahn DAG validation, float and critical paths;
* hard ``dispatch_actuation=False`` simulation-only safety guard,
  ``Logistics-Comp-10`` suite and deterministic SHA-256 export.

Nothing requires ``/mnt/nas`` to be mounted; the NAS root is only a default
destination and every writer accepts an override.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import numbers
import os
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

try:  # parallel PR owns the SDK; import lazily and tolerate absence.
    from tools.cere_intelligence.domains import domain_sdk as _domain_sdk
except ImportError:  # pragma: no cover - depends on sibling PR
    _domain_sdk = None

DOMAIN_ID = "logistics"
SCHEMA_VERSION = "1.0"
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/logistics")
ET = ZoneInfo("America/New_York")
DOMAIN_SDK_AVAILABLE = _domain_sdk is not None
EPS = 1e-12


def _now_et() -> str:
    return datetime.now(ET).isoformat()


# --------------------------------------------------------------------------- errors
class LogisticsError(Exception):
    """Base class for fail-closed logistics errors."""


class LogisticsInputError(LogisticsError, ValueError):
    """Invalid (non-finite, boolean, negative, malformed) input."""


class InfeasibleRoutingError(LogisticsError):
    """Routing instance is infeasible (e.g. a demand exceeds vehicle capacity)."""


class CyclicDependencyError(LogisticsError):
    """Project network contains a dependency cycle."""


class UnknownPredecessorError(LogisticsError):
    """Task references a predecessor that is not defined."""


class DispatchActuationGuardError(LogisticsError):
    """Live fleet/ERP dispatch attempted without valid governance authorization."""


# ------------------------------------------------------------------- validation
def _real(x: Any, name: str, *, positive: bool = False, nonneg: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        raise LogisticsInputError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise LogisticsInputError(f"{name} must be finite, got {v}")
    if positive and v <= 0.0:
        raise LogisticsInputError(f"{name} must be > 0, got {v}")
    if nonneg and v < 0.0:
        raise LogisticsInputError(f"{name} must be >= 0, got {v}")
    return v


def _int(x: Any, name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Integral):
        raise LogisticsInputError(f"{name} must be an integer, got {type(x).__name__}")
    v = int(x)
    if minimum is not None and v < minimum:
        raise LogisticsInputError(f"{name} must be >= {minimum}, got {v}")
    return v


def _seq(xs: Any, name: str, *, nonneg: bool = False) -> List[float]:
    if isinstance(xs, (str, bytes)) or not hasattr(xs, "__len__") or len(xs) == 0:
        raise LogisticsInputError(f"{name} must be a non-empty sequence")
    return [_real(v, f"{name}[{i}]", nonneg=nonneg) for i, v in enumerate(xs)]


def _dist_matrix(d: Any, name: str = "distance_matrix") -> np.ndarray:
    try:
        arr = np.asarray(d)
    except Exception as exc:  # noqa: BLE001
        raise LogisticsInputError(f"{name} is not array-like: {exc}") from exc
    if arr.dtype.kind not in "iuf" or arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise LogisticsInputError(f"{name} must be a square real matrix")
    a = arr.astype(float)
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise LogisticsInputError(f"{name} must be finite and non-negative")
    if np.any(np.diag(a) != 0):
        raise LogisticsInputError(f"{name} must have a zero diagonal")
    return a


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


# ============================================================ TSP / 2-opt
@dataclass(frozen=True)
class TSPResult:
    tour: Tuple[int, ...]  # closed tour, starts and ends at start_node
    initial_tour: Tuple[int, ...]
    initial_length: float
    optimized_length: float
    improvement_pct: float
    two_opt_swaps: int
    is_2opt_optimal: bool


def tour_length(tour: Sequence[int], D: np.ndarray) -> float:
    return float(math.fsum(D[tour[i], tour[i + 1]] for i in range(len(tour) - 1)))


def _two_opt(tour: List[int], D: np.ndarray) -> Tuple[List[int], int]:
    """First-improvement 2-opt on a closed tour (first == last fixed) until no improving swap exists."""
    n = len(tour)
    swaps = 0
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                a, b, c, d = tour[i - 1], tour[i], tour[j], tour[j + 1]
                delta = (D[a, c] + D[b, d]) - (D[a, b] + D[c, d])
                if delta < -1e-12:
                    tour[i:j + 1] = reversed(tour[i:j + 1])
                    swaps += 1
                    improved = True
    return tour, swaps


def is_2opt_optimal(tour: Sequence[int], D: np.ndarray, tol: float = 1e-12) -> bool:
    """Exhaustively confirm no 2-opt move improves the closed tour by more than ``tol``."""
    n = len(tour)
    for i in range(1, n - 2):
        for j in range(i + 1, n - 1):
            a, b, c, d = tour[i - 1], tour[i], tour[j], tour[j + 1]
            if (D[a, c] + D[b, d]) - (D[a, b] + D[c, d]) < -tol:
                return False
    return True


def solve_tsp(distance_matrix: Any, start_node: int = 0) -> TSPResult:
    """Nearest-neighbour construction + deterministic 2-opt to a 2-opt local optimum."""
    D = _dist_matrix(distance_matrix)
    n = D.shape[0]
    s = _int(start_node, "start_node", minimum=0)
    if s >= n:
        raise LogisticsInputError("start_node out of range")
    unvisited = set(range(n)) - {s}
    tour = [s]
    while unvisited:
        cur = tour[-1]
        nxt = min(unvisited, key=lambda k: (D[cur, k], k))
        tour.append(nxt)
        unvisited.remove(nxt)
    tour.append(s)
    init = tuple(tour)
    init_len = tour_length(tour, D)
    tour, swaps = _two_opt(tour, D)
    opt_len = tour_length(tour, D)
    pct = 0.0 if init_len <= 0 else max(0.0, (init_len - opt_len) / init_len * 100.0)
    return TSPResult(tuple(tour), init, init_len, opt_len, pct, swaps, is_2opt_optimal(tour, D))


# =============================================================== CVRP
@dataclass(frozen=True)
class CVRPVerification:
    valid: bool
    violations: Tuple[str, ...]
    total_distance: float
    route_distances: Tuple[float, ...]
    route_loads: Tuple[float, ...]


def verify_cvrp_solution(routes: Sequence[Sequence[int]], demands: Sequence[float], vehicle_capacity: float,
                         distance_matrix: Any, depot: int = 0) -> CVRPVerification:
    """Independent CVRP check; never raises on an infeasible *solution*, reports reasons instead."""
    D = _dist_matrix(distance_matrix)
    n = D.shape[0]
    dem = _seq(demands, "demands", nonneg=True)
    cap = _real(vehicle_capacity, "vehicle_capacity", positive=True)
    dep = _int(depot, "depot", minimum=0)
    if len(dem) != n:
        raise LogisticsInputError("demands length must equal number of nodes")
    if dep >= n:
        raise LogisticsInputError("depot out of range")
    viol: List[str] = []
    seen: Dict[int, int] = {}
    dists: List[float] = []
    loads: List[float] = []
    for r, route in enumerate(routes):
        try:
            nodes = [_int(v, f"routes[{r}] node") for v in route]
        except LogisticsInputError as exc:
            viol.append(f"route {r}: {exc}")
            continue
        if len(nodes) < 3 or nodes[0] != dep or nodes[-1] != dep:
            viol.append(f"route {r}: must start and end at depot {dep} and visit >= 1 customer")
        if any(v < 0 or v >= n for v in nodes):
            viol.append(f"route {r}: node index out of range")
            continue
        custs = [v for v in nodes[1:-1]]
        if any(v == dep for v in custs):
            viol.append(f"route {r}: depot appears mid-route")
        load = float(math.fsum(dem[v] for v in custs if v != dep))
        loads.append(load)
        if load > cap + 1e-9:
            viol.append(f"route {r}: load {load:g} exceeds capacity {cap:g}")
        for v in custs:
            if v != dep:
                seen[v] = seen.get(v, 0) + 1
        dists.append(tour_length(nodes, D))
    for v in range(n):
        if v == dep:
            continue
        c = seen.get(v, 0)
        if c == 0:
            viol.append(f"customer {v} is not visited")
        elif c > 1:
            viol.append(f"customer {v} is visited {c} times")
    total = float(math.fsum(dists))
    return CVRPVerification(not viol, tuple(viol), total, tuple(dists), tuple(loads))


@dataclass(frozen=True)
class CVRPResult:
    routes: Tuple[Tuple[int, ...], ...]
    total_distance: float
    route_loads: Tuple[float, ...]
    verification: CVRPVerification
    feasible: bool
    savings_merges: int


def _improve_route(route: List[int], D: np.ndarray) -> List[int]:
    if len(route) >= 4:
        route, _ = _two_opt(list(route), D)
    return route


def solve_cvrp(distance_matrix: Any, demands: Sequence[float], vehicle_capacity: float, depot: int = 0) -> CVRPResult:
    """Deterministic Clarke-Wright savings + per-route 2-opt; verified before returning."""
    D = _dist_matrix(distance_matrix)
    n = D.shape[0]
    dem = _seq(demands, "demands", nonneg=True)
    cap = _real(vehicle_capacity, "vehicle_capacity", positive=True)
    dep = _int(depot, "depot", minimum=0)
    if len(dem) != n or dep >= n:
        raise LogisticsInputError("demands length must equal number of nodes and depot must be in range")
    customers = [i for i in range(n) if i != dep]
    for i in customers:
        if dem[i] > cap + 1e-12:
            raise InfeasibleRoutingError(f"customer {i} demand {dem[i]:g} exceeds vehicle capacity {cap:g}")
    if not customers:
        raise LogisticsInputError("instance has no customers")
    routes: Dict[int, List[int]] = {i: [i] for i in customers}
    owner = {i: i for i in customers}
    load = {i: dem[i] for i in customers}
    savings = sorted(
        ((D[dep, i] + D[dep, j] - D[i, j], i, j) for a, i in enumerate(customers) for j in customers[a + 1:]),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    merges = 0
    for s, i, j in savings:
        if s <= EPS:
            break
        ri, rj = owner[i], owner[j]
        if ri == rj or load[ri] + load[rj] > cap + 1e-12:
            continue
        A, Bq = routes[ri], routes[rj]
        # i and j must be route endpoints; orient so that A ends with i and B starts with j
        if A[-1] == i and Bq[0] == j:
            merged = A + Bq
        elif A[0] == i and Bq[-1] == j:
            merged = Bq + A
        elif A[-1] == i and Bq[-1] == j:
            merged = A + Bq[::-1]
        elif A[0] == i and Bq[0] == j:
            merged = A[::-1] + Bq
        else:
            continue
        routes[ri] = merged
        load[ri] += load[rj]
        for v in Bq:
            owner[v] = ri
        del routes[rj], load[rj]
        merges += 1
    final: List[Tuple[int, ...]] = []
    for key in sorted(routes, key=lambda k: min(routes[k])):
        full = [dep] + routes[key] + [dep]
        final.append(tuple(_improve_route(full, D)))
    ver = verify_cvrp_solution(final, dem, cap, D, dep)
    if not ver.valid:
        raise InfeasibleRoutingError("internal error: solver produced invalid CVRP: " + "; ".join(ver.violations))
    return CVRPResult(tuple(final), ver.total_distance, ver.route_loads, ver, True, merges)


# ====================================================== inventory
@dataclass(frozen=True)
class EOQResult:
    eoq: float
    annual_cost: float
    orders_per_year: float
    cycle_time_years: float
    ordering_cost_per_year: float
    holding_cost_per_year: float


def compute_eoq(annual_demand: float, ordering_cost: float, holding_cost: float) -> EOQResult:
    """``EOQ = sqrt(2 D S / H)``; cost excludes purchase cost: ``D S/Q + H Q/2``."""
    D = _real(annual_demand, "annual_demand", positive=True)
    S = _real(ordering_cost, "ordering_cost", positive=True)
    H = _real(holding_cost, "holding_cost", positive=True)
    q = math.sqrt(2.0 * D * S / H)
    oc, hc = D * S / q, H * q / 2.0
    return EOQResult(q, oc + hc, D / q, q / D, oc, hc)


def eoq_cost(annual_demand: float, ordering_cost: float, holding_cost: float, q: float) -> float:
    q = _real(q, "q", positive=True)
    return annual_demand * ordering_cost / q + holding_cost * q / 2.0


@dataclass(frozen=True)
class ReorderPointResult:
    z_score: float
    safety_stock: float
    lead_time_demand: float
    reorder_point: float


def compute_reorder_point(mean_demand_per_period: float, std_demand_per_period: float, lead_time_periods: float,
                          service_level: float = 0.95, z_score: Optional[float] = None) -> ReorderPointResult:
    """``z = Phi^-1(SL)``; ``SS = z sigma sqrt(L)``; ``ROP = mu L + SS``."""
    mu = _real(mean_demand_per_period, "mean_demand_per_period", nonneg=True)
    sigma = _real(std_demand_per_period, "std_demand_per_period", nonneg=True)
    L = _real(lead_time_periods, "lead_time_periods", positive=True)
    if z_score is None:
        sl = _real(service_level, "service_level")
        if not 0.0 < sl < 1.0:
            raise LogisticsInputError("service_level must be in (0, 1)")
        z = NormalDist().inv_cdf(sl)
    else:
        z = _real(z_score, "z_score")
    ss = z * sigma * math.sqrt(L)
    return ReorderPointResult(z, ss, mu * L, mu * L + ss)


@dataclass(frozen=True)
class SSPolicyResult:
    on_hand: Tuple[float, ...]  # end-of-period on-hand
    orders: Tuple[float, ...]
    arrivals: Tuple[float, ...]
    fulfilled: Tuple[float, ...]
    stockouts: Tuple[float, ...]
    total_demand: float
    total_fulfilled: float
    total_stockout: float
    fill_rate: float
    stockout_rate: float  # fraction of periods with any stockout
    avg_on_hand: float
    order_variance: float
    demand_variance: float
    bullwhip_ratio: float
    conservation_residual: float


def simulate_s_S_policy(demands: Sequence[float], reorder_point_s: float, order_up_to_S: float, lead_time: int,
                        initial_inventory: float) -> SSPolicyResult:
    """Periodic-review ``(s, S)``; lost sales.

    Order of events per period: receive arrivals due now -> demand served from on-hand ->
    review inventory position (on-hand + pipeline); if ``<= s`` order up to ``S``
    (arrives ``lead_time`` periods later).
    """
    dem = _seq(demands, "demands", nonneg=True)
    s = _real(reorder_point_s, "reorder_point_s")
    S = _real(order_up_to_S, "order_up_to_S", positive=True)
    L = _int(lead_time, "lead_time", minimum=0)
    inv0 = _real(initial_inventory, "initial_inventory", nonneg=True)
    if S < s:
        raise LogisticsInputError("order_up_to_S must be >= reorder_point_s")
    T = len(dem)
    on_hand = inv0
    pipeline = [0.0] * (T + L + 1)
    oh, orders, arr, ful, so = [], [], [], [], []
    for t in range(T):
        a = pipeline[t]
        on_hand += a
        f = min(on_hand, dem[t])
        on_hand -= f
        position = on_hand + math.fsum(pipeline[t + 1:])
        q = (S - position) if position <= s else 0.0
        q = max(q, 0.0)
        if q > 0.0:
            if L == 0:
                on_hand += q  # instantaneous replenishment at end of period
            else:
                pipeline[t + L] += q
        oh.append(on_hand)
        orders.append(q)
        arr.append(a)
        ful.append(f)
        so.append(dem[t] - f)
    td, tf = math.fsum(dem), math.fsum(ful)
    dv = float(np.var(dem))
    ov = float(np.var(orders))
    if dv > 0:
        bw = ov / dv
    else:
        bw = math.inf if ov > 0 else 1.0
    # conservation: inv0 + arrivals(+L=0 orders) - fulfilled = final on-hand
    immediate = math.fsum(orders) if L == 0 else 0.0
    resid = abs(inv0 + math.fsum(arr) + immediate - tf - on_hand)
    return SSPolicyResult(
        tuple(oh), tuple(orders), tuple(arr), tuple(ful), tuple(so), td, tf, math.fsum(so),
        1.0 if td == 0 else tf / td, sum(1 for x in so if x > 1e-12) / T, math.fsum(oh) / T, ov, dv, bw, resid,
    )


# ============================================================ min-cost flow
@dataclass(frozen=True)
class FlowEdge:
    u: int
    v: int
    capacity: float
    unit_cost: float


@dataclass(frozen=True)
class MinCostFlowResult:
    feasible: bool
    flow_value: float
    target_flow: float
    total_cost: float
    edge_flows: Tuple[float, ...]
    conservation_ok: bool
    capacity_ok: bool
    no_negative_cycle: bool
    optimal_certificate: bool
    augmentations: int
    reason: str


def _has_negative_cycle(n: int, arcs: List[List[float]]) -> bool:
    """arcs entries: [u, v, residual_cap, cost]; Bellman-Ford from a virtual source on residual arcs."""
    dist = [0.0] * n
    for _ in range(n):
        changed = False
        for u, v, cap, cost in arcs:
            if cap > 1e-12 and dist[int(u)] + cost < dist[int(v)] - 1e-9:
                dist[int(v)] = dist[int(u)] + cost
                changed = True
        if not changed:
            return False
    return True


def solve_min_cost_flow(num_nodes: int, edges: Sequence[FlowEdge], source: int, sink: int,
                        target_flow: float) -> MinCostFlowResult:
    """Exact SSAP: repeatedly augment along a Bellman-Ford shortest residual path.

    Fails closed (``feasible=False``) when max flow < ``target_flow``.  Negative unit costs are
    allowed provided the initial network has no negative-cost cycle (certified).
    """
    n = _int(num_nodes, "num_nodes", minimum=2)
    src, snk = _int(source, "source", minimum=0), _int(sink, "sink", minimum=0)
    if src >= n or snk >= n or src == snk:
        raise LogisticsInputError("source/sink must be distinct nodes inside the graph")
    target = _real(target_flow, "target_flow", nonneg=True)
    es = list(edges)
    for i, e in enumerate(es):
        if not isinstance(e, FlowEdge):
            raise LogisticsInputError("edges must be FlowEdge")
        _int(e.u, f"edge {i}.u", minimum=0)
        _int(e.v, f"edge {i}.v", minimum=0)
        if e.u >= n or e.v >= n or e.u == e.v:
            raise LogisticsInputError(f"edge {i} has invalid endpoints")
        _real(e.capacity, f"edge {i}.capacity", nonneg=True)
        _real(e.unit_cost, f"edge {i}.unit_cost")
    m = len(es)
    # arc 2k forward, 2k+1 reverse
    arcs: List[List[float]] = []
    for e in es:
        arcs.append([e.u, e.v, float(e.capacity), float(e.unit_cost)])
        arcs.append([e.v, e.u, 0.0, -float(e.unit_cost)])
    if _has_negative_cycle(n, [[a[0], a[1], a[2], a[3]] for a in arcs if a[2] > 0]):
        raise LogisticsInputError("network contains a negative-cost cycle with positive capacity (unbounded)")
    sent = 0.0
    augs = 0
    while target - sent > 1e-12:
        dist = [math.inf] * n
        pred: List[int] = [-1] * n
        dist[src] = 0.0
        for _ in range(n - 1):
            changed = False
            for k, (u, v, cap, cost) in enumerate(arcs):
                u, v = int(u), int(v)
                if cap > 1e-12 and dist[u] + cost < dist[v] - 1e-12:
                    dist[v] = dist[u] + cost
                    pred[v] = k
                    changed = True
            if not changed:
                break
        if math.isinf(dist[snk]):
            break
        push = target - sent
        v = snk
        while v != src:
            k = pred[v]
            push = min(push, arcs[k][2])
            v = int(arcs[k][0])
        v = snk
        while v != src:
            k = pred[v]
            arcs[k][2] -= push
            arcs[k ^ 1][2] += push
            v = int(arcs[k][0])
        sent += push
        augs += 1
    flows = tuple(float(arcs[2 * k + 1][2]) for k in range(m))
    cap_ok = all(-1e-12 <= f <= es[k].capacity + 1e-12 for k, f in enumerate(flows))
    bal = [0.0] * n
    for k, e in enumerate(es):
        bal[e.u] -= flows[k]
        bal[e.v] += flows[k]
    cons = all(abs(bal[i]) < 1e-9 for i in range(n) if i not in (src, snk)) and abs(bal[snk] - sent) < 1e-9 \
        and abs(bal[src] + sent) < 1e-9
    no_neg = not _has_negative_cycle(n, [a for a in arcs if a[2] > 1e-12])
    cost = float(math.fsum(flows[k] * es[k].unit_cost for k in range(m)))
    feasible = sent >= target - 1e-9
    certificate = feasible and cons and cap_ok and no_neg
    reason = "ok" if feasible else f"max flow {sent:g} < target {target:g}"
    return MinCostFlowResult(feasible, float(sent), target, cost, flows, cons, cap_ok, no_neg, certificate, augs, reason)


# =================================================================== CPM
@dataclass(frozen=True)
class CPMTask:
    task_id: str
    duration: float
    predecessors: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CPMResult:
    es: Dict[str, float]
    ef: Dict[str, float]
    ls: Dict[str, float]
    lf: Dict[str, float]
    total_float: Dict[str, float]
    free_float: Dict[str, float]
    project_duration: float
    critical_tasks: Tuple[str, ...]
    critical_paths: Tuple[Tuple[str, ...], ...]
    topological_order: Tuple[str, ...]


def solve_cpm(tasks: Sequence[CPMTask]) -> CPMResult:
    """Exact CPM with Kahn DAG validation (fail closed on cycles / unknown predecessors)."""
    if not tasks:
        raise LogisticsInputError("tasks must be non-empty")
    dur: Dict[str, float] = {}
    preds: Dict[str, Tuple[str, ...]] = {}
    for t in tasks:
        if not isinstance(t, CPMTask):
            raise LogisticsInputError("tasks must be CPMTask")
        if not isinstance(t.task_id, str) or not t.task_id:
            raise LogisticsInputError("task_id must be a non-empty string")
        if t.task_id in dur:
            raise LogisticsInputError(f"duplicate task_id {t.task_id!r}")
        dur[t.task_id] = _real(t.duration, f"task {t.task_id!r} duration", nonneg=True)
        preds[t.task_id] = tuple(dict.fromkeys(t.predecessors))
    for tid, ps in preds.items():
        for p in ps:
            if p not in dur:
                raise UnknownPredecessorError(f"task {tid!r} has unknown predecessor {p!r}")
            if p == tid:
                raise CyclicDependencyError(f"task {tid!r} depends on itself")
    succ: Dict[str, List[str]] = {t: [] for t in dur}
    indeg = {t: len(ps) for t, ps in preds.items()}
    for t, ps in preds.items():
        for p in ps:
            succ[p].append(t)
    order_index = {t.task_id: i for i, t in enumerate(tasks)}
    q = deque(sorted((t for t, d in indeg.items() if d == 0), key=order_index.get))
    topo: List[str] = []
    while q:
        t = q.popleft()
        topo.append(t)
        for s in sorted(succ[t], key=order_index.get):
            indeg[s] -= 1
            if indeg[s] == 0:
                q.append(s)
    if len(topo) != len(dur):
        stuck = sorted(t for t, d in indeg.items() if d > 0)
        raise CyclicDependencyError(f"dependency cycle among tasks {stuck}")
    es: Dict[str, float] = {}
    ef: Dict[str, float] = {}
    for t in topo:
        es[t] = max((ef[p] for p in preds[t]), default=0.0)
        ef[t] = es[t] + dur[t]
    pd_ = max(ef.values())
    ls: Dict[str, float] = {}
    lf: Dict[str, float] = {}
    for t in reversed(topo):
        lf[t] = min((ls[s] for s in succ[t]), default=pd_)
        ls[t] = lf[t] - dur[t]
    tol = 1e-9
    tf = {t: ls[t] - es[t] for t in dur}
    ff = {t: (min((es[s] for s in succ[t]), default=pd_) - ef[t]) for t in dur}
    crit = tuple(t for t in topo if abs(tf[t]) <= tol)
    crit_set = set(crit)
    paths: List[Tuple[str, ...]] = []

    def walk(t: str, acc: List[str]) -> None:
        acc.append(t)
        nxt = [s for s in sorted(succ[t], key=order_index.get) if s in crit_set and abs(es[s] - ef[t]) <= tol]
        if not nxt:
            if abs(ef[t] - pd_) <= tol:
                paths.append(tuple(acc))
        for s in nxt:
            walk(s, acc)
        acc.pop()

    for t in sorted((t for t in crit if not any(p in crit_set and abs(ef[p] - es[t]) <= tol for p in preds[t])),
                    key=order_index.get):
        if abs(es[t]) <= tol:
            walk(t, [])
    return CPMResult(es, ef, ls, lf, tf, ff, float(pd_), crit, tuple(paths), tuple(topo))


# ========================================================== governance + guard
ACTUATION_SCOPE = "dispatch_actuation"


@dataclass(frozen=True)
class GovernanceAuthorization:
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
                raise DispatchActuationGuardError(f"authorization field {nm!r} missing")
        if self.digest != self._digest(self.authorizer, self.ticket_id, self.scope, self.expires_at_et):
            raise DispatchActuationGuardError("authorization digest mismatch")
        if self.scope != required_scope:
            raise DispatchActuationGuardError(f"authorization scope {self.scope!r} != {required_scope!r}")
        try:
            exp = datetime.fromisoformat(self.expires_at_et)
        except ValueError as exc:
            raise DispatchActuationGuardError("authorization expiry is not ISO-8601") from exc
        if exp.tzinfo is None or exp <= datetime.now(ET):
            raise DispatchActuationGuardError("authorization expired or timezone-naive")
        if "Z" in self.expires_at_et.upper() or exp.utcoffset() != exp.astimezone(ET).utcoffset():
            raise DispatchActuationGuardError("authorization expiry must use an America/New_York (Eastern Time) offset")


@dataclass(frozen=True)
class DispatchReceipt:
    action: str
    target: str
    payload: Any
    dispatched: bool
    status: str
    timestamp_et: str


CAPABILITIES: Tuple[str, ...] = (
    "solve_tsp", "solve_cvrp", "verify_cvrp_solution", "compute_eoq", "compute_reorder_point",
    "simulate_s_S_policy", "solve_min_cost_flow", "solve_cpm", "dispatch_actuation_guard",
)


class LogisticsLab:
    """Simulation-only logistics lab; live fleet/ERP dispatch is guarded and off by default."""

    domain_id = DOMAIN_ID

    def __init__(
        self,
        dispatch_actuation: bool = False,
        governance_authorization: Optional[GovernanceAuthorization] = None,
        storage_root: Optional[Path] = None,
        dispatch_sink: Optional[Callable[[str, str, Any], None]] = None,
    ) -> None:
        if not isinstance(dispatch_actuation, bool):
            raise LogisticsInputError("dispatch_actuation must be a bool")
        self.storage_root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT
        self._authorization = governance_authorization
        self._sink = dispatch_sink
        self.dispatch_actuation = False
        self.audit_log: List[DispatchReceipt] = []
        if dispatch_actuation:
            self.enable_dispatch_actuation(governance_authorization)

    def enable_dispatch_actuation(self, authorization: Optional[GovernanceAuthorization]) -> None:
        if authorization is None:
            raise DispatchActuationGuardError("dispatch actuation requires governance authorization")
        authorization.validate(ACTUATION_SCOPE)
        self._authorization = authorization
        self.dispatch_actuation = True

    def _actuate(self, action: str, target: str, payload: Any) -> DispatchReceipt:
        if not self.dispatch_actuation or self._authorization is None:
            raise DispatchActuationGuardError("dispatch_actuation=False: lab is simulation-only")
        self._authorization.validate(ACTUATION_SCOPE)
        if self._sink is not None:
            self._sink(action, target, payload)
            rec = DispatchReceipt(action, target, payload, True, "dispatched", _now_et())
        else:
            rec = DispatchReceipt(action, target, payload, False, "accepted_no_sink", _now_et())
        self.audit_log.append(rec)
        return rec

    def dispatch_vehicle(self, vehicle_id: str, route: Sequence[int]) -> DispatchReceipt:
        if not self.dispatch_actuation:
            raise DispatchActuationGuardError("dispatch_actuation=False: fleet dispatch rejected")
        return self._actuate("fleet_dispatch", str(vehicle_id), [_int(v, "route node", minimum=0) for v in route])

    def place_purchase_order(self, sku: str, quantity: float) -> DispatchReceipt:
        if not self.dispatch_actuation:
            raise DispatchActuationGuardError("dispatch_actuation=False: ERP purchase order rejected")
        return self._actuate("erp_purchase_order", str(sku), _real(quantity, "quantity", positive=True))

    solve_tsp = staticmethod(solve_tsp)
    solve_cvrp = staticmethod(solve_cvrp)
    verify_cvrp_solution = staticmethod(verify_cvrp_solution)
    compute_eoq = staticmethod(compute_eoq)
    compute_reorder_point = staticmethod(compute_reorder_point)
    simulate_s_S_policy = staticmethod(simulate_s_S_policy)
    solve_min_cost_flow = staticmethod(solve_min_cost_flow)
    solve_cpm = staticmethod(solve_cpm)

    def manifest(self) -> DomainManifest:
        return DomainManifest(
            DOMAIN_ID, "Logistics & Supply-Chain Lab", SCHEMA_VERSION, str(self.storage_root), CAPABILITIES,
            {"dispatch_actuation": self.dispatch_actuation, "simulation_only": not self.dispatch_actuation},
            DOMAIN_SDK_AVAILABLE, _now_et(),
        )

    def run_comp_suite(self) -> CompSuiteReport:
        return run_logistics_comp_10()

    def export_horizontal_knowledge(self, output_path: Optional[Path] = None) -> Dict[str, Any]:
        return export_horizontal_knowledge(output_path)


# ===================================================== Logistics-Comp-10 suite
def _task(name: str, fn: Callable[[], Tuple[bool, Dict[str, Any], str]]) -> CompTaskResult:
    try:
        ok, metrics, detail = fn()
    except Exception as exc:  # noqa: BLE001 - a crashing task is a failed task
        return CompTaskResult(name, False, {}, f"{type(exc).__name__}: {exc}")
    return CompTaskResult(name, bool(ok), metrics, detail)


def _euclid(pts: Sequence[Tuple[float, float]]) -> np.ndarray:
    p = np.array(pts, dtype=float)
    return np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))


_CROSS_PTS = [(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)]  # NN tour crosses itself
_CVRP_PTS = [(0, 0), (0, 4), (1, 5), (4, 0), (5, 1), (-4, 0), (-5, -1), (0, -4)]
_CVRP_DEM = [0, 4, 4, 4, 4, 4, 4, 4]


def _t_tsp() -> Tuple[bool, Dict[str, Any], str]:
    D = _euclid([(0, 0), (2, 2), (2, 0), (0, 2), (1, 1)])
    r = solve_tsp(D)
    brute = min(tour_length((0,) + p + (0,), D) for p in itertools.permutations(range(1, 5)))
    return r.is_2opt_optimal and r.optimized_length <= r.initial_length + 1e-12 and r.optimized_length < brute * 1.15, {
        "initial": r.initial_length, "optimized": r.optimized_length, "optimum": brute}, "2-opt"


def _t_cvrp() -> Tuple[bool, Dict[str, Any], str]:
    D = _euclid(_CVRP_PTS)
    r = solve_cvrp(D, _CVRP_DEM, 12)
    return r.feasible and r.verification.valid and len(r.routes) >= 3, {"routes": len(r.routes), "distance": r.total_distance}, "savings"


def _t_cvrp_verify() -> Tuple[bool, Dict[str, Any], str]:
    D = _euclid(_CVRP_PTS)
    over = verify_cvrp_solution([(0, 1, 2, 3, 0), (0, 4, 5, 6, 7, 0)], _CVRP_DEM, 12, D)
    miss = verify_cvrp_solution([(0, 1, 2, 0)], _CVRP_DEM, 12, D)
    return (not over.valid) and (not miss.valid) and any("capacity" in v for v in over.violations) and any(
        "not visited" in v for v in miss.violations), {"over": len(over.violations), "missing": len(miss.violations)}, "verifier"


def _t_eoq() -> Tuple[bool, Dict[str, Any], str]:
    r = compute_eoq(1200.0, 100.0, 6.0)
    expected = math.sqrt(2 * 1200 * 100 / 6.0)
    return abs(r.eoq - expected) < 1e-12 and eoq_cost(1200, 100, 6, r.eoq * 1.1) > r.annual_cost, {"eoq": r.eoq}, "EOQ"


def _t_rop() -> Tuple[bool, Dict[str, Any], str]:
    r = compute_reorder_point(100.0, 20.0, 4, z_score=1.645)
    ok = abs(r.safety_stock - 1.645 * 20.0 * 2.0) < 1e-12 and abs(r.reorder_point - (400.0 + 65.8)) < 1e-9
    r2 = compute_reorder_point(100.0, 20.0, 4, 0.95)
    return ok and abs(r2.z_score - NormalDist().inv_cdf(0.95)) < 1e-15, {"rop": r.reorder_point}, "safety stock"


def _t_ss() -> Tuple[bool, Dict[str, Any], str]:
    rng = np.random.default_rng(11)
    dem = [float(x) for x in rng.integers(5, 16, size=200)]
    r = simulate_s_S_policy(dem, 40.0, 90.0, 2, 60.0)
    return r.conservation_residual < 1e-9 and 0.0 < r.fill_rate <= 1.0 and r.bullwhip_ratio > 1.0, {
        "fill_rate": r.fill_rate, "bullwhip": r.bullwhip_ratio}, "(s,S)"


def _t_mcf() -> Tuple[bool, Dict[str, Any], str]:
    edges = [FlowEdge(0, 1, 2, 1), FlowEdge(0, 2, 2, 2), FlowEdge(1, 2, 1, 0), FlowEdge(1, 3, 1, 3), FlowEdge(2, 3, 2, 1)]
    r = solve_min_cost_flow(4, edges, 0, 3, 3)
    bad = solve_min_cost_flow(4, edges, 0, 3, 5)
    return r.feasible and abs(r.total_cost - 9.0) < 1e-9 and r.optimal_certificate and not bad.feasible, {
        "cost": r.total_cost, "infeasible_flow": bad.flow_value}, "SSAP"


def _t_cpm() -> Tuple[bool, Dict[str, Any], str]:
    tasks = [CPMTask("A", 3), CPMTask("B", 2, ("A",)), CPMTask("C", 4, ("A",)), CPMTask("D", 2, ("B", "C"))]
    r = solve_cpm(tasks)
    try:
        solve_cpm([CPMTask("X", 1, ("Y",)), CPMTask("Y", 1, ("X",))])
        cyc = False
    except CyclicDependencyError:
        cyc = True
    return r.project_duration == 9.0 and r.critical_paths == (("A", "C", "D"),) and r.total_float["B"] == 2.0 and cyc, {
        "duration": r.project_duration}, "CPM"


def _t_guard() -> Tuple[bool, Dict[str, Any], str]:
    lab = LogisticsLab()
    blocked = []
    for fn in (lambda: lab.dispatch_vehicle("v1", [0, 1, 0]), lambda: lab.place_purchase_order("sku", 5.0),
               lambda: LogisticsLab(dispatch_actuation=True)):
        try:
            fn()
            blocked.append(False)
        except DispatchActuationGuardError:
            blocked.append(True)
    return all(blocked) and lab.dispatch_actuation is False, {"blocked": blocked}, "simulation-only"


def run_logistics_comp_10() -> CompSuiteReport:
    tasks = (
        _task("tsp_nearest_neighbour_2opt_local_optimum", _t_tsp),
        _task("cvrp_clarke_wright_verified", _t_cvrp),
        _task("cvrp_verifier_rejects_invalid", _t_cvrp_verify),
        _task("eoq_closed_form_and_minimality", _t_eoq),
        _task("reorder_point_safety_stock", _t_rop),
        _task("s_S_policy_fill_rate_bullwhip", _t_ss),
        _task("min_cost_flow_optimality_certificate", _t_mcf),
        _task("cpm_critical_path_and_cycle_detection", _t_cpm),
        _task("dispatch_actuation_guard", _t_guard),
        _task("cvrp_capacity_infeasible_fails_closed", _t_cvrp_infeasible),
    )
    passed = sum(t.passed for t in tasks)
    return CompSuiteReport("Logistics-Comp-10", DOMAIN_ID, tasks, passed, len(tasks), passed == len(tasks), _now_et())


def _t_cvrp_infeasible() -> Tuple[bool, Dict[str, Any], str]:
    try:
        solve_cvrp(_euclid(_CVRP_PTS), [0, 40, 1, 1, 1, 1, 1, 1], 12)
    except InfeasibleRoutingError:
        return True, {"raised": True}, "demand > capacity"
    return False, {"raised": False}, "should have raised"


# ================================================================= export
def export_horizontal_knowledge(output_path: Optional[Path] = None) -> Dict[str, Any]:
    """Deterministic SHA-256-signed knowledge bundle; writes only if ``output_path`` is given."""
    suite = run_logistics_comp_10()
    payload = {
        "domain_id": DOMAIN_ID,
        "schema_version": SCHEMA_VERSION,
        "default_storage_root": str(DEFAULT_STORAGE_ROOT),
        "capabilities": list(CAPABILITIES),
        "invariants": {
            "tsp": "nearest-neighbour + 2-opt until no improving swap exists (2-opt local optimum)",
            "cvrp": "Clarke-Wright savings + per-route 2-opt; verifier: exact cover, depot ends, load <= capacity",
            "eoq": "sqrt(2 D S / H)",
            "reorder_point": "mu L + z sigma sqrt(L), z = Phi^-1(service level)",
            "s_S": "bullwhip = Var(orders)/Var(demand); fill rate = fulfilled/demand",
            "min_cost_flow": "SSAP + Bellman-Ford; optimal iff residual graph has no negative cycle",
            "cpm": "Kahn DAG check; TF = LS - ES; critical iff TF == 0",
        },
        "safety": {"dispatch_actuation_default": False, "simulation_only": True},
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
