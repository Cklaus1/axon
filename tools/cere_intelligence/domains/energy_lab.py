"""Energy & power-grid deep vertical domain lab (``domain_id="energy"``).

Real, numerically rigorous solvers (stdlib + numpy only):

* linearized DC power flow with exact Kirchhoff verification and N-1 contingency
  screening (islanding and post-contingency thermal overloads fail closed);
* BESS arbitrage: exact LP (dense Bland-rule simplex, globally optimal) plus a
  strict schedule simulator with asymmetric-efficiency energy-conservation proof;
* generation economics (discounted-cash-flow LCOE, capacity factor) and grid
  stability (swing-equation RoCoF, aggregate inertia, minimum inertia);
* hard ``grid_actuation=False`` simulation-only safety guard;
* ``Energy-Comp-10`` verification suite and deterministic SHA-256 export.

Nothing requires ``/mnt/nas`` to be mounted; the NAS root is only a default
destination and every writer accepts an override.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

try:  # parallel PR owns the SDK; import lazily and tolerate absence.
    from tools.cere_intelligence.domains import domain_sdk as _domain_sdk
except ImportError:  # pragma: no cover - depends on sibling PR
    _domain_sdk = None

DOMAIN_ID = "energy"
SCHEMA_VERSION = "1.0"
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/energy")
ET = ZoneInfo("America/New_York")
DOMAIN_SDK_AVAILABLE = _domain_sdk is not None
FLOW_TOL_MW = 1e-9
BALANCE_TOL_MW = 1e-9


def _now_et() -> str:
    return datetime.now(ET).isoformat()


# --------------------------------------------------------------------------- errors
class EnergyError(Exception):
    """Base class for fail-closed energy-domain errors."""


class EnergyInputError(EnergyError, ValueError):
    """Invalid (non-finite, boolean, negative, malformed) input."""


class PowerFlowError(EnergyError):
    """Power flow is infeasible, singular or fails verification."""


class IslandingError(PowerFlowError):
    """The in-service network is disconnected (islanded)."""


class BESSInfeasibleError(EnergyError):
    """BESS schedule/spec violates a physical bound."""


class GridActuationGuardError(EnergyError):
    """Live grid actuation attempted without valid governance authorization."""


# ------------------------------------------------------------------- validation
def _real(x: Any, name: str, *, positive: bool = False, nonneg: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        raise EnergyInputError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise EnergyInputError(f"{name} must be finite, got {v}")
    if positive and v <= 0.0:
        raise EnergyInputError(f"{name} must be > 0, got {v}")
    if nonneg and v < 0.0:
        raise EnergyInputError(f"{name} must be >= 0, got {v}")
    return v


def _int(x: Any, name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Integral):
        raise EnergyInputError(f"{name} must be an integer, got {type(x).__name__}")
    v = int(x)
    if minimum is not None and v < minimum:
        raise EnergyInputError(f"{name} must be >= {minimum}, got {v}")
    return v


def _series(xs: Any, name: str, *, nonneg: bool = False) -> np.ndarray:
    if isinstance(xs, (str, bytes)) or not hasattr(xs, "__len__") or len(xs) == 0:
        raise EnergyInputError(f"{name} must be a non-empty sequence")
    return np.array([_real(v, f"{name}[{i}]", nonneg=nonneg) for i, v in enumerate(xs)], dtype=float)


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


# ============================================================= DC power flow
@dataclass(frozen=True)
class BusSpec:
    bus_id: Hashable
    p_gen_mw: float
    p_load_mw: float
    is_slack: bool = False


@dataclass(frozen=True)
class LineSpec:
    line_id: Hashable
    from_bus: Hashable
    to_bus: Hashable
    reactance_pu: float
    thermal_limit_mw: float
    in_service: bool = True


@dataclass(frozen=True)
class ThermalViolation:
    line_id: Hashable
    flow_mw: float
    limit_mw: float
    loading_pct: float


@dataclass(frozen=True)
class DCPowerFlowResult:
    theta_rad: Dict[Hashable, float]
    flows_mw: Dict[Hashable, float]
    loading_pct: Dict[Hashable, float]
    slack_bus: Hashable
    slack_generation_mw: float
    bus_mismatch_mw: Dict[Hashable, float]
    max_mismatch_mw: float
    violations: Tuple[ThermalViolation, ...]
    s_base_mva: float

    @property
    def is_secure(self) -> bool:
        return not self.violations


def _validate_network(buses: Sequence[BusSpec], lines: Sequence[LineSpec], s_base_mva: float):
    s_base = _real(s_base_mva, "s_base_mva", positive=True)
    if not buses:
        raise EnergyInputError("network needs at least one bus")
    ids: List[Hashable] = []
    for b in buses:
        if not isinstance(b, BusSpec):
            raise EnergyInputError("buses must be BusSpec")
        _real(b.p_gen_mw, f"bus {b.bus_id!r} p_gen_mw", nonneg=True)
        _real(b.p_load_mw, f"bus {b.bus_id!r} p_load_mw", nonneg=True)
        if not isinstance(b.is_slack, bool):
            raise EnergyInputError("is_slack must be bool")
        ids.append(b.bus_id)
    if len(set(ids)) != len(ids):
        raise EnergyInputError("duplicate bus_id")
    slacks = [b for b in buses if b.is_slack]
    if len(slacks) != 1:
        raise PowerFlowError(f"exactly one slack bus required, found {len(slacks)}")
    lids = []
    for ln in lines:
        if not isinstance(ln, LineSpec):
            raise EnergyInputError("lines must be LineSpec")
        if ln.from_bus not in ids or ln.to_bus not in ids:
            raise EnergyInputError(f"line {ln.line_id!r} references unknown bus")
        if ln.from_bus == ln.to_bus:
            raise EnergyInputError(f"line {ln.line_id!r} is a self-loop")
        _real(ln.reactance_pu, f"line {ln.line_id!r} reactance_pu", positive=True)
        _real(ln.thermal_limit_mw, f"line {ln.line_id!r} thermal_limit_mw", positive=True)
        if not isinstance(ln.in_service, bool):
            raise EnergyInputError("in_service must be bool")
        lids.append(ln.line_id)
    if len(set(lids)) != len(lids):
        raise EnergyInputError("duplicate line_id")
    return s_base, ids, slacks[0]


def _is_connected(ids: Sequence[Hashable], lines: Sequence[LineSpec]) -> bool:
    adj: Dict[Hashable, List[Hashable]] = {i: [] for i in ids}
    for ln in lines:
        if ln.in_service:
            adj[ln.from_bus].append(ln.to_bus)
            adj[ln.to_bus].append(ln.from_bus)
    seen = {ids[0]}
    dq = deque([ids[0]])
    while dq:
        for nb in adj[dq.popleft()]:
            if nb not in seen:
                seen.add(nb)
                dq.append(nb)
    return len(seen) == len(ids)


def solve_dc_power_flow(buses: Sequence[BusSpec], lines: Sequence[LineSpec],
                        s_base_mva: float = 100.0) -> DCPowerFlowResult:
    """Solve ``B_red theta_red = P_red`` (pu) with ``theta_slack = 0`` and verify Kirchhoff balance."""
    s_base, ids, slack = _validate_network(buses, lines, s_base_mva)
    if not _is_connected(ids, lines):
        raise IslandingError("in-service network is disconnected (islanded)")
    n = len(ids)
    idx = {b: i for i, b in enumerate(ids)}
    B = np.zeros((n, n))
    active = [ln for ln in lines if ln.in_service]
    for ln in active:
        i, j, b = idx[ln.from_bus], idx[ln.to_bus], 1.0 / float(ln.reactance_pu)
        B[i, i] += b
        B[j, j] += b
        B[i, j] -= b
        B[j, i] -= b
    bus_by_id = {b.bus_id: b for b in buses}
    inj_mw = np.array([bus_by_id[b].p_gen_mw - bus_by_id[b].p_load_mw for b in ids], dtype=float)
    s = idx[slack.bus_id]
    keep = [i for i in range(n) if i != s]
    theta = np.zeros(n)
    if keep:
        Br = B[np.ix_(keep, keep)]
        if float(np.linalg.cond(Br)) > 1e13:
            raise PowerFlowError("reduced susceptance matrix is singular / ill-conditioned")
        try:
            theta[keep] = np.linalg.solve(Br, inj_mw[keep] / s_base)
        except np.linalg.LinAlgError as exc:
            raise PowerFlowError("reduced susceptance matrix is singular") from exc
    if not np.all(np.isfinite(theta)):
        raise PowerFlowError("non-finite bus angles")
    flows: Dict[Hashable, float] = {}
    loading: Dict[Hashable, float] = {}
    net_out = np.zeros(n)
    viol: List[ThermalViolation] = []
    for ln in lines:
        if not ln.in_service:
            flows[ln.line_id] = 0.0
            loading[ln.line_id] = 0.0
            continue
        i, j = idx[ln.from_bus], idx[ln.to_bus]
        f = (theta[i] - theta[j]) / float(ln.reactance_pu) * s_base
        flows[ln.line_id] = float(f)
        loading[ln.line_id] = float(abs(f) / ln.thermal_limit_mw * 100.0)
        net_out[i] += f
        net_out[j] -= f
        if abs(f) > ln.thermal_limit_mw + FLOW_TOL_MW:
            viol.append(ThermalViolation(ln.line_id, float(f), float(ln.thermal_limit_mw), loading[ln.line_id]))
    slack_gen = float(net_out[s] + bus_by_id[slack.bus_id].p_load_mw)
    mismatch: Dict[Hashable, float] = {}
    for b in ids:
        i = idx[b]
        gen = slack_gen if i == s else bus_by_id[b].p_gen_mw
        mismatch[b] = float(gen - bus_by_id[b].p_load_mw - net_out[i])
    mm = max(abs(v) for v in mismatch.values())
    if mm >= BALANCE_TOL_MW:
        raise PowerFlowError(f"Kirchhoff nodal balance residual {mm:.3e} MW exceeds tolerance")
    return DCPowerFlowResult({b: float(theta[idx[b]]) for b in ids}, flows, loading, slack.bus_id, slack_gen,
                             mismatch, float(mm), tuple(viol), s_base)


@dataclass(frozen=True)
class ContingencyResult:
    line_id: Hashable
    islanded: bool
    solved: bool
    violations: Tuple[ThermalViolation, ...]
    max_loading_pct: float
    reason: str

    @property
    def secure(self) -> bool:
        return self.solved and not self.islanded and not self.violations


@dataclass(frozen=True)
class NMinus1Report:
    base: DCPowerFlowResult
    contingencies: Tuple[ContingencyResult, ...]
    insecure_lines: Tuple[Hashable, ...]
    islanding_lines: Tuple[Hashable, ...]
    overload_lines: Tuple[Hashable, ...]
    is_n1_secure: bool
    worst_loading_pct: float


def run_n_minus_1_contingency(buses: Sequence[BusSpec], lines: Sequence[LineSpec],
                              s_base_mva: float = 100.0) -> NMinus1Report:
    base = solve_dc_power_flow(buses, lines, s_base_mva)
    results: List[ContingencyResult] = []
    for ln in lines:
        if not ln.in_service:
            continue
        modified = [LineSpec(l.line_id, l.from_bus, l.to_bus, l.reactance_pu, l.thermal_limit_mw,
                             False if l.line_id == ln.line_id else l.in_service) for l in lines]
        try:
            r = solve_dc_power_flow(buses, modified, s_base_mva)
        except IslandingError as exc:
            results.append(ContingencyResult(ln.line_id, True, False, (), math.inf, str(exc)))
            continue
        except PowerFlowError as exc:
            results.append(ContingencyResult(ln.line_id, False, False, (), math.inf, str(exc)))
            continue
        worst = max([v for v in r.loading_pct.values()] or [0.0])
        results.append(ContingencyResult(ln.line_id, False, True, r.violations, worst,
                                         "overload" if r.violations else "ok"))
    isl = tuple(c.line_id for c in results if c.islanded)
    ovl = tuple(c.line_id for c in results if c.violations)
    insecure = tuple(c.line_id for c in results if not c.secure)
    secure = base.is_secure and not insecure
    worst = max([c.max_loading_pct for c in results] + [max(base.loading_pct.values(), default=0.0)])
    return NMinus1Report(base, tuple(results), insecure, isl, ovl, secure, float(worst))


# ================================================================== BESS
@dataclass(frozen=True)
class BESSSpec:
    soc_min_mwh: float
    soc_max_mwh: float
    soc_init_mwh: float
    p_charge_max_mw: float
    p_discharge_max_mw: float
    eta_charge: float = 0.95
    eta_discharge: float = 0.95

    def validate(self) -> None:
        lo = _real(self.soc_min_mwh, "soc_min_mwh", nonneg=True)
        hi = _real(self.soc_max_mwh, "soc_max_mwh", positive=True)
        s0 = _real(self.soc_init_mwh, "soc_init_mwh", nonneg=True)
        if lo > hi:
            raise EnergyInputError("soc_min_mwh must be <= soc_max_mwh")
        if not lo <= s0 <= hi:
            raise BESSInfeasibleError("soc_init_mwh outside [soc_min_mwh, soc_max_mwh]")
        _real(self.p_charge_max_mw, "p_charge_max_mw", nonneg=True)
        _real(self.p_discharge_max_mw, "p_discharge_max_mw", nonneg=True)
        for nm in ("eta_charge", "eta_discharge"):
            e = _real(getattr(self, nm), nm)
            if not 0.0 < e <= 1.0:
                raise EnergyInputError(f"{nm} must be in (0, 1], got {e}")


@dataclass(frozen=True)
class BESSSimResult:
    soc_mwh: Tuple[float, ...]  # length T+1
    e_grid_in_mwh: float
    e_grid_out_mwh: float
    e_charged_internal_mwh: float
    e_discharged_internal_mwh: float
    e_losses_mwh: float
    soc_delta_mwh: float
    conservation_residual_internal: float
    conservation_residual_grid: float
    revenue: Optional[float]
    feasible: bool


def simulate_bess_schedule(spec: BESSSpec, p_charge_mw: Sequence[float], p_discharge_mw: Sequence[float],
                           dt_hours: float = 1.0, prices_per_mwh: Optional[Sequence[float]] = None,
                           tol: float = 1e-9) -> BESSSimResult:
    """Simulate a schedule; any bound violation raises :class:`BESSInfeasibleError` (fail closed)."""
    spec.validate()
    dt = _real(dt_hours, "dt_hours", positive=True)
    tol = _real(tol, "tol", positive=True)
    pc = _series(p_charge_mw, "p_charge_mw")
    pd = _series(p_discharge_mw, "p_discharge_mw")
    if pc.shape != pd.shape:
        raise EnergyInputError("charge and discharge series must have equal length")
    prices = None if prices_per_mwh is None else _series(prices_per_mwh, "prices_per_mwh")
    if prices is not None and prices.shape != pc.shape:
        raise EnergyInputError("prices length must equal schedule length")
    if np.any(pc < -tol) or np.any(pc > spec.p_charge_max_mw + tol):
        raise BESSInfeasibleError("charge power outside [0, p_charge_max_mw]")
    if np.any(pd < -tol) or np.any(pd > spec.p_discharge_max_mw + tol):
        raise BESSInfeasibleError("discharge power outside [0, p_discharge_max_mw]")
    if np.any(np.minimum(pc, pd) > tol):
        raise BESSInfeasibleError("simultaneous charge and discharge")
    ec, ed = spec.eta_charge, spec.eta_discharge
    soc = [float(spec.soc_init_mwh)]
    for c, d in zip(pc, pd):
        soc.append(soc[-1] + dt * (ec * float(c) - float(d) / ed))
    if min(soc) < spec.soc_min_mwh - tol or max(soc) > spec.soc_max_mwh + tol:
        raise BESSInfeasibleError("state of charge leaves [soc_min_mwh, soc_max_mwh]")
    e_in = float(np.sum(pc) * dt)
    e_out = float(np.sum(pd) * dt)
    e_ci = float(np.sum(pc) * dt * ec)
    e_di = float(np.sum(pd) * dt / ed)
    losses = (e_in - e_ci) + (e_di - e_out)
    dsoc = soc[-1] - soc[0]
    r1 = abs(dsoc - (e_ci - e_di))
    r2 = abs((e_in - e_out - losses) - dsoc)
    if r1 >= 1e-9 or r2 >= 1e-9:
        raise BESSInfeasibleError(f"energy conservation residual too large ({r1:.3e}, {r2:.3e})")
    rev = None if prices is None else float(np.sum(prices * (pd - pc)) * dt)
    return BESSSimResult(tuple(soc), e_in, e_out, e_ci, e_di, float(losses), float(dsoc), float(r1), float(r2), rev, True)


def _simplex_max(c: np.ndarray, A: np.ndarray, b: np.ndarray, max_iter: int = 200000) -> Tuple[np.ndarray, float]:
    """Maximize ``c.x`` s.t. ``A x <= b`` (b >= 0), ``x >= 0`` with Bland's anti-cycling rule."""
    m, n = A.shape
    if np.any(b < 0):
        raise EnergyError("simplex requires b >= 0 (slack basis must be feasible)")
    T = np.zeros((m + 1, n + m + 1))
    T[:m, :n] = A
    T[:m, n:n + m] = np.eye(m)
    T[:m, -1] = b
    scale = max(1.0, float(np.max(np.abs(c))))
    T[m, :n] = -c / scale
    basis = list(range(n, n + m))
    eps = 1e-11
    for _ in range(max_iter):
        row = T[m, :-1]
        cand = np.flatnonzero(row < -eps)
        if cand.size == 0:
            break
        e = int(cand[0])  # Bland: lowest index
        col = T[:m, e]
        pos = np.flatnonzero(col > 1e-10)
        if pos.size == 0:
            raise EnergyError("LP unbounded (should be impossible for bounded BESS)")
        ratios = T[pos, -1] / col[pos]
        rmin = float(np.min(ratios))
        ties = pos[ratios <= rmin + 1e-12]
        r = int(min(ties, key=lambda k: basis[k]))
        T[r, :] /= T[r, e]
        for k in range(m + 1):
            if k != r and T[k, e] != 0.0:
                T[k, :] -= T[k, e] * T[r, :]
        basis[r] = e
    else:
        raise EnergyError("simplex iteration limit reached")
    x = np.zeros(n + m)
    for k, bv in enumerate(basis):
        x[bv] = T[k, -1]
    return np.maximum(x[:n], 0.0), float(T[m, -1] * scale)


@dataclass(frozen=True)
class BESSDispatchResult:
    p_charge_mw: Tuple[float, ...]
    p_discharge_mw: Tuple[float, ...]
    soc_mwh: Tuple[float, ...]
    revenue: float
    profit: float
    lp_revenue_bound: float
    globally_optimal: bool
    simulation: BESSSimResult


def optimize_bess_dispatch(spec: BESSSpec, prices_per_mwh: Sequence[float], dt_hours: float = 1.0) -> BESSDispatchResult:
    """Revenue-maximizing arbitrage via an exact LP (globally optimal).

    ``max sum_t p_t (pd_t - pc_t) dt`` subject to SoC / power bounds.  The zero schedule is
    feasible so profit >= 0.  Simultaneous charge+discharge is never LP-optimal for
    ``p_t >= 0`` when losses exist.  At negative prices the LP relaxation can profit from
    simultaneous charge+discharge ("burning" energy); such a schedule is illegal here, so it is
    netted at identical SoC and ``globally_optimal`` is reported ``False`` (feasible, with the LP
    upper bound in ``lp_revenue_bound``).
    """
    spec.validate()
    dt = _real(dt_hours, "dt_hours", positive=True)
    p = _series(prices_per_mwh, "prices_per_mwh")
    T = len(p)
    a, bcoef = dt * spec.eta_charge, dt / spec.eta_discharge
    cum = np.tril(np.ones((T, T)))
    Cc, Cd = a * cum, -bcoef * cum  # SoC_t - SoC_0 = Cc pc + Cd pd
    eye = np.eye(T)
    A = np.vstack([
        np.hstack([Cc, Cd]),
        np.hstack([-Cc, -Cd]),
        np.hstack([eye, np.zeros((T, T))]),
        np.hstack([np.zeros((T, T)), eye]),
    ])
    rhs = np.concatenate([
        np.full(T, spec.soc_max_mwh - spec.soc_init_mwh),
        np.full(T, spec.soc_init_mwh - spec.soc_min_mwh),
        np.full(T, spec.p_charge_max_mw),
        np.full(T, spec.p_discharge_max_mw),
    ])
    c = np.concatenate([-p * dt, p * dt])
    x, lp_val = _simplex_max(c, A, rhs)
    pc = np.clip(x[:T], 0.0, spec.p_charge_max_mw)
    pd = np.clip(x[T:], 0.0, spec.p_discharge_max_mw)
    tiny = 1e-10
    pc[pc < tiny] = 0.0
    pd[pd < tiny] = 0.0
    optimal = True
    both = np.minimum(pc, pd) > 0.0
    if np.any(both):
        optimal = False
        for t in np.flatnonzero(both):  # net at identical SoC change
            net = a * pc[t] - bcoef * pd[t]
            if net >= 0:
                pc[t], pd[t] = net / a, 0.0
            else:
                pc[t], pd[t] = 0.0, -net / bcoef
    # remove sub-tolerance SoC bound overshoot caused by float noise
    sim = simulate_bess_schedule(spec, pc, pd, dt, p, tol=1e-9)
    revenue = float(sim.revenue)  # type: ignore[arg-type]
    if revenue < -1e-9:
        raise BESSInfeasibleError("optimizer returned negative profit (internal error)")
    return BESSDispatchResult(tuple(float(v) for v in pc), tuple(float(v) for v in pd), sim.soc_mwh,
                              revenue, max(revenue, 0.0), float(lp_val), optimal, sim)


# ================================================== generation economics
def compute_lcoe(
    capex: float,
    annual_energy_mwh: float,
    lifetime_years: int,
    discount_rate: float,
    fixed_om_per_year: float = 0.0,
    variable_om_per_mwh: float = 0.0,
    fuel_cost_per_mwh: float = 0.0,
    degradation_rate: float = 0.0,
) -> float:
    """Discounted LCOE in $/MWh.

    ``LCOE = (CapEx + sum_t [FOM + (VOM+fuel) E_t]/(1+r)^t) / sum_t E_t/(1+r)^t`` with
    ``E_t = E_1 (1-d)^(t-1)``; years t = 1..N, CapEx at t = 0.  ``r == 0`` is handled exactly.
    """
    capex = _real(capex, "capex", nonneg=True)
    e1 = _real(annual_energy_mwh, "annual_energy_mwh", positive=True)
    n = _int(lifetime_years, "lifetime_years", minimum=1)
    r = _real(discount_rate, "discount_rate", nonneg=True)
    fom = _real(fixed_om_per_year, "fixed_om_per_year", nonneg=True)
    vom = _real(variable_om_per_mwh, "variable_om_per_mwh", nonneg=True)
    fuel = _real(fuel_cost_per_mwh, "fuel_cost_per_mwh", nonneg=True)
    d = _real(degradation_rate, "degradation_rate", nonneg=True)
    if d >= 1.0:
        raise EnergyInputError("degradation_rate must be < 1")
    disc = [1.0 / (1.0 + r) ** t for t in range(1, n + 1)]  # r == 0 -> all ones
    energy = [e1 * (1.0 - d) ** (t - 1) for t in range(1, n + 1)]
    pv_energy = math.fsum(e * f for e, f in zip(energy, disc))
    pv_cost = capex + math.fsum((fom + (vom + fuel) * e) * f for e, f in zip(energy, disc))
    return pv_cost / pv_energy


def compute_capacity_factor(
    nameplate_mw: float,
    power_series_mw: Optional[Sequence[float]] = None,
    interval_hours: float = 1.0,
    total_energy_mwh: Optional[float] = None,
    total_hours: Optional[float] = None,
    tol: float = 1e-9,
) -> float:
    """``CF = E / (P_nameplate * hours)`` from a power series or from scalar totals."""
    P = _real(nameplate_mw, "nameplate_mw", positive=True)
    if (power_series_mw is None) == (total_energy_mwh is None):
        raise EnergyInputError("provide exactly one of power_series_mw or total_energy_mwh")
    if power_series_mw is not None:
        dt = _real(interval_hours, "interval_hours", positive=True)
        s = _series(power_series_mw, "power_series_mw", nonneg=True)
        if np.any(s > P * (1 + tol) + tol):
            raise EnergyInputError("power sample exceeds nameplate_mw")
        energy, hours = float(np.sum(s) * dt), float(len(s) * dt)
    else:
        energy = _real(total_energy_mwh, "total_energy_mwh", nonneg=True)
        if total_hours is None:
            raise EnergyInputError("total_hours required with total_energy_mwh")
        hours = _real(total_hours, "total_hours", positive=True)
        if energy > P * hours * (1 + tol) + tol:
            raise EnergyInputError("total_energy_mwh exceeds nameplate * hours")
    return min(1.0, energy / (P * hours))


@dataclass(frozen=True)
class GeneratorInertia:
    h_sec: float
    s_rated_mva: float
    online: bool = True


def aggregate_system_inertia(generators: Sequence[GeneratorInertia], s_base_mva: float) -> float:
    """``H_sys = sum_i H_i S_i / S_base`` over online units (seconds on system base)."""
    sb = _real(s_base_mva, "s_base_mva", positive=True)
    if not generators:
        raise EnergyInputError("generators must be non-empty")
    total = []
    for i, g in enumerate(generators):
        if not isinstance(g, GeneratorInertia):
            raise EnergyInputError("generators must be GeneratorInertia")
        h = _real(g.h_sec, f"generators[{i}].h_sec", positive=True)
        s = _real(g.s_rated_mva, f"generators[{i}].s_rated_mva", positive=True)
        if g.online:
            total.append(h * s)
    return math.fsum(total) / sb


@dataclass(frozen=True)
class RoCoFResult:
    rocof_hz_s: float
    abs_rocof_hz_s: float
    rocof_limit_hz_s: Optional[float]
    stable: bool
    h_min_sec: Optional[float]
    h_margin_sec: Optional[float]


def minimum_inertia_for_rocof(delta_p_mw: float, s_base_mva: float, rocof_limit_hz_s: float,
                              f0_hz: float = 50.0) -> float:
    """``H_min = |dP| f0 / (2 S_base RoCoF_limit)``."""
    dp = _real(delta_p_mw, "delta_p_mw")
    sb = _real(s_base_mva, "s_base_mva", positive=True)
    lim = _real(rocof_limit_hz_s, "rocof_limit_hz_s", positive=True)
    f0 = _real(f0_hz, "f0_hz", positive=True)
    return abs(dp) * f0 / (2.0 * sb * lim)


def compute_rocof(delta_p_mw: float, h_sys_sec: float, s_base_mva: float, f0_hz: float = 50.0,
                  rocof_limit_hz_s: Optional[float] = None) -> RoCoFResult:
    """Swing equation ``df/dt = dP f0 / (2 H S_base)`` (dP > 0: generation deficit gives -df/dt by convention)."""
    dp = _real(delta_p_mw, "delta_p_mw")
    h = _real(h_sys_sec, "h_sys_sec", positive=True)
    sb = _real(s_base_mva, "s_base_mva", positive=True)
    f0 = _real(f0_hz, "f0_hz", positive=True)
    rocof = (dp * f0) / (2.0 * h * sb)
    if rocof_limit_hz_s is None:
        return RoCoFResult(rocof, abs(rocof), None, True, None, None)
    lim = _real(rocof_limit_hz_s, "rocof_limit_hz_s", positive=True)
    hmin = minimum_inertia_for_rocof(dp, sb, lim, f0)
    return RoCoFResult(rocof, abs(rocof), lim, abs(rocof) <= lim, hmin, h - hmin)


# ========================================================== governance + guard
ACTUATION_SCOPE = "grid_actuation"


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
                raise GridActuationGuardError(f"authorization field {nm!r} missing")
        if self.digest != self._digest(self.authorizer, self.ticket_id, self.scope, self.expires_at_et):
            raise GridActuationGuardError("authorization digest mismatch")
        if self.scope != required_scope:
            raise GridActuationGuardError(f"authorization scope {self.scope!r} != {required_scope!r}")
        try:
            exp = datetime.fromisoformat(self.expires_at_et)
        except ValueError as exc:
            raise GridActuationGuardError("authorization expiry is not ISO-8601") from exc
        if exp.tzinfo is None or exp <= datetime.now(ET):
            raise GridActuationGuardError("authorization expired or timezone-naive")
        if "Z" in self.expires_at_et.upper() or exp.utcoffset() != exp.astimezone(ET).utcoffset():
            raise GridActuationGuardError("authorization expiry must use an America/New_York (Eastern Time) offset")


@dataclass(frozen=True)
class ActuationReceipt:
    action: str
    target: str
    value: Any
    dispatched: bool
    status: str
    timestamp_et: str


CAPABILITIES: Tuple[str, ...] = (
    "solve_dc_power_flow", "run_n_minus_1_contingency", "optimize_bess_dispatch", "simulate_bess_schedule",
    "compute_lcoe", "compute_capacity_factor", "compute_rocof", "aggregate_system_inertia",
    "grid_actuation_guard",
)


class EnergyLab:
    """Simulation-only energy lab; live grid actuation is guarded and off by default."""

    domain_id = DOMAIN_ID

    def __init__(
        self,
        grid_actuation: bool = False,
        governance_authorization: Optional[GovernanceAuthorization] = None,
        storage_root: Optional[Path] = None,
        scada_sink: Optional[Callable[[str, str, Any], None]] = None,
    ) -> None:
        if not isinstance(grid_actuation, bool):
            raise EnergyInputError("grid_actuation must be a bool")
        self.storage_root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT
        self._authorization = governance_authorization
        self._sink = scada_sink
        self.grid_actuation = False
        self.audit_log: List[ActuationReceipt] = []
        if grid_actuation:
            self.enable_grid_actuation(governance_authorization)

    def enable_grid_actuation(self, authorization: Optional[GovernanceAuthorization]) -> None:
        if authorization is None:
            raise GridActuationGuardError("grid actuation requires governance authorization")
        authorization.validate(ACTUATION_SCOPE)
        self._authorization = authorization
        self.grid_actuation = True

    def _actuate(self, action: str, target: str, value: Any) -> ActuationReceipt:
        if not self.grid_actuation or self._authorization is None:
            raise GridActuationGuardError("grid_actuation=False: lab is simulation-only")
        self._authorization.validate(ACTUATION_SCOPE)
        if self._sink is not None:
            self._sink(action, target, value)
            rec = ActuationReceipt(action, target, value, True, "dispatched", _now_et())
        else:
            rec = ActuationReceipt(action, target, value, False, "accepted_no_sink", _now_et())
        self.audit_log.append(rec)
        return rec

    def scada_write(self, point: str, value: float) -> ActuationReceipt:
        if not self.grid_actuation:
            raise GridActuationGuardError("grid_actuation=False: SCADA write rejected")
        return self._actuate("scada_write", str(point), _real(value, "value"))

    def operate_breaker(self, breaker_id: str, close: bool) -> ActuationReceipt:
        if not self.grid_actuation:
            raise GridActuationGuardError("grid_actuation=False: breaker operation rejected")
        if not isinstance(close, bool):
            raise EnergyInputError("close must be bool")
        return self._actuate("breaker", str(breaker_id), close)

    def dispatch_setpoint(self, unit_id: str, setpoint_mw: float) -> ActuationReceipt:
        if not self.grid_actuation:
            raise GridActuationGuardError("grid_actuation=False: dispatch setpoint rejected")
        return self._actuate("dispatch", str(unit_id), _real(setpoint_mw, "setpoint_mw", nonneg=True))

    solve_dc_power_flow = staticmethod(solve_dc_power_flow)
    run_n_minus_1_contingency = staticmethod(run_n_minus_1_contingency)
    optimize_bess_dispatch = staticmethod(optimize_bess_dispatch)
    simulate_bess_schedule = staticmethod(simulate_bess_schedule)
    compute_lcoe = staticmethod(compute_lcoe)
    compute_capacity_factor = staticmethod(compute_capacity_factor)
    compute_rocof = staticmethod(compute_rocof)

    def manifest(self) -> DomainManifest:
        return DomainManifest(
            DOMAIN_ID, "Energy & Power-Grid Lab", SCHEMA_VERSION, str(self.storage_root), CAPABILITIES,
            {"grid_actuation": self.grid_actuation, "simulation_only": not self.grid_actuation},
            DOMAIN_SDK_AVAILABLE, _now_et(),
        )

    def run_comp_suite(self) -> CompSuiteReport:
        return run_energy_comp_10()

    def export_horizontal_knowledge(self, output_path: Optional[Path] = None) -> Dict[str, Any]:
        return export_horizontal_knowledge(output_path)


# ======================================================== Energy-Comp-10 suite
def _task(name: str, fn: Callable[[], Tuple[bool, Dict[str, Any], str]]) -> CompTaskResult:
    try:
        ok, metrics, detail = fn()
    except Exception as exc:  # noqa: BLE001 - a crashing task is a failed task
        return CompTaskResult(name, False, {}, f"{type(exc).__name__}: {exc}")
    return CompTaskResult(name, bool(ok), metrics, detail)


def _triangle(limit: float = 100.0) -> Tuple[List[BusSpec], List[LineSpec]]:
    buses = [BusSpec(1, 150.0, 0.0, True), BusSpec(2, 0.0, 60.0), BusSpec(3, 0.0, 90.0)]
    lines = [LineSpec("L12", 1, 2, 0.1, limit), LineSpec("L13", 1, 3, 0.1, limit), LineSpec("L23", 2, 3, 0.1, limit)]
    return buses, lines


def _t_dcpf() -> Tuple[bool, Dict[str, Any], str]:
    b, l = _triangle()
    r = solve_dc_power_flow(b, l)
    # symmetric triangle: f12 = 70, f13 = 80, f23 = 10 (hand solved)
    err = max(abs(r.flows_mw["L12"] - 70.0), abs(r.flows_mw["L13"] - 80.0), abs(r.flows_mw["L23"] - 10.0))
    return err < 1e-9 and r.max_mismatch_mw < 1e-9, {"flow_err": err, "mismatch": r.max_mismatch_mw}, "meshed triangle"


def _t_thermal() -> Tuple[bool, Dict[str, Any], str]:
    b, l = _triangle(limit=75.0)
    r = solve_dc_power_flow(b, l)
    ids = [v.line_id for v in r.violations]
    return ids == ["L13"], {"violations": ids, "loading": r.violations[0].loading_pct if r.violations else 0.0}, "overload"


def _t_n1() -> Tuple[bool, Dict[str, Any], str]:
    b, l = _triangle(limit=200.0)
    ok_rep = run_n_minus_1_contingency(b, l)
    b2, l2 = _triangle(limit=100.0)
    bad_rep = run_n_minus_1_contingency(b2, l2)
    return ok_rep.is_n1_secure and not bad_rep.is_n1_secure, {
        "secure_worst_pct": ok_rep.worst_loading_pct, "insecure_lines": [str(x) for x in bad_rep.insecure_lines]}, "N-1"


def _t_island() -> Tuple[bool, Dict[str, Any], str]:
    buses = [BusSpec(1, 50.0, 0.0, True), BusSpec(2, 0.0, 50.0)]
    lines = [LineSpec("L", 1, 2, 0.1, 100.0)]
    try:
        solve_dc_power_flow(buses, [LineSpec("L", 1, 2, 0.1, 100.0, False)])
        direct = False
    except IslandingError:
        direct = True
    rep = run_n_minus_1_contingency(buses, lines)
    return direct and rep.islanding_lines == ("L",) and not rep.is_n1_secure, {"islanding": [str(x) for x in rep.islanding_lines]}, "radial"


def _bess_spec() -> BESSSpec:
    return BESSSpec(0.0, 10.0, 0.0, 5.0, 5.0, 0.9, 0.9)


def _t_bess_opt() -> Tuple[bool, Dict[str, Any], str]:
    r = optimize_bess_dispatch(_bess_spec(), [10.0, 10.0, 50.0, 50.0])
    expected = 9.0 * 0.9 * 50.0 - 10.0 * 10.0  # 305
    return abs(r.revenue - expected) < 1e-6 and r.globally_optimal, {"revenue": r.revenue, "expected": expected}, "arbitrage LP"


def _t_bess_cons() -> Tuple[bool, Dict[str, Any], str]:
    r = optimize_bess_dispatch(_bess_spec(), [30.0, 5.0, 80.0, 20.0, 5.0, 90.0])
    s = r.simulation
    return (s.conservation_residual_internal < 1e-9 and s.conservation_residual_grid < 1e-9 and r.profit > 0), {
        "res_internal": s.conservation_residual_internal, "res_grid": s.conservation_residual_grid, "profit": r.profit}, "conservation"


def _t_bess_failclosed() -> Tuple[bool, Dict[str, Any], str]:
    outcomes = []
    for pc, pd in (([6.0], [0.0]), ([1.0], [1.0]), ([0.0], [1.0])):
        try:
            simulate_bess_schedule(_bess_spec(), pc, pd)
            outcomes.append(False)
        except BESSInfeasibleError:
            outcomes.append(True)
    return all(outcomes), {"rejected": outcomes}, "bounds"


def _t_lcoe_cf() -> Tuple[bool, Dict[str, Any], str]:
    l0 = compute_lcoe(1000.0, 10.0, 10, 0.0, fixed_om_per_year=50.0, variable_om_per_mwh=2.0)
    expected0 = (1000.0 + 10 * 50.0 + 10 * 10.0 * 2.0) / 100.0
    cf = compute_capacity_factor(100.0, [50.0, 100.0, 0.0, 50.0])
    return abs(l0 - expected0) < 1e-12 and abs(cf - 0.5) < 1e-12, {"lcoe_r0": l0, "cf": cf}, "economics"


def _t_rocof_guard() -> Tuple[bool, Dict[str, Any], str]:
    r = compute_rocof(500.0, 4.0, 10000.0, 50.0, rocof_limit_hz_s=1.0)
    expected = 500.0 * 50.0 / (2 * 4.0 * 10000.0)
    lab = EnergyLab()
    blocked = []
    for fn in (lambda: lab.scada_write("p", 1.0), lambda: lab.operate_breaker("b", True),
               lambda: lab.dispatch_setpoint("u", 1.0), lambda: EnergyLab(grid_actuation=True)):
        try:
            fn()
            blocked.append(False)
        except GridActuationGuardError:
            blocked.append(True)
    return abs(r.rocof_hz_s - expected) < 1e-15 and r.stable and all(blocked), {"rocof": r.rocof_hz_s, "blocked": blocked}, "rocof+guard"


def run_energy_comp_10() -> CompSuiteReport:
    tasks = (
        _task("dc_power_flow_meshed_kirchhoff", _t_dcpf),
        _task("thermal_limit_violation_detected", _t_thermal),
        _task("n_minus_1_security_screening", _t_n1),
        _task("islanding_fails_closed", _t_island),
        _task("bess_arbitrage_lp_optimal", _t_bess_opt),
        _task("bess_energy_conservation", _t_bess_cons),
        _task("bess_infeasible_schedules_rejected", _t_bess_failclosed),
        _task("lcoe_zero_discount_and_capacity_factor", _t_lcoe_cf),
        _task("rocof_swing_equation_and_guard", _t_rocof_guard),
        _task("lcoe_positive_discount_closed_form", _t_lcoe_closed),
    )
    passed = sum(t.passed for t in tasks)
    return CompSuiteReport("Energy-Comp-10", DOMAIN_ID, tasks, passed, len(tasks), passed == len(tasks), _now_et())


def _t_lcoe_closed() -> Tuple[bool, Dict[str, Any], str]:
    r, n, d = 0.08, 20, 0.005
    capex, e1, fom = 2_000_000.0, 5000.0, 20_000.0
    got = compute_lcoe(capex, e1, n, r, fixed_om_per_year=fom, degradation_rate=d)
    q = (1 - d) / (1 + r)
    pv_e = e1 / (1 + r) * (1 - q ** n) / (1 - q)
    annuity = (1 - (1 + r) ** -n) / r
    expected = (capex + fom * annuity) / pv_e
    return abs(got - expected) < 1e-9, {"lcoe": got, "closed_form": expected}, "geometric series"


# ================================================================= export
def export_horizontal_knowledge(output_path: Optional[Path] = None) -> Dict[str, Any]:
    """Deterministic SHA-256-signed knowledge bundle; writes only if ``output_path`` is given."""
    suite = run_energy_comp_10()
    payload = {
        "domain_id": DOMAIN_ID,
        "schema_version": SCHEMA_VERSION,
        "default_storage_root": str(DEFAULT_STORAGE_ROOT),
        "capabilities": list(CAPABILITIES),
        "invariants": {
            "dc_power_flow": "B_red theta_red = P_red (pu); f_ij = (theta_i - theta_j)/x_ij * S_base; nodal residual < 1e-9 MW",
            "n_minus_1": "each in-service line outaged; islanding and thermal overload both insecure",
            "bess": "SoC_{t+1} = SoC_t + dt (eta_c pc - pd/eta_d); exact LP optimum via Bland simplex",
            "lcoe": "(CapEx + PV(FOM + (VOM+fuel) E_t)) / PV(E_t), E_t = E_1 (1-d)^(t-1)",
            "rocof": "df/dt = dP f0 / (2 H S_base)",
        },
        "safety": {"grid_actuation_default": False, "simulation_only": True},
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
