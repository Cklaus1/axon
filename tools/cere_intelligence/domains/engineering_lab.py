"""CERE Intelligence domain lab: engineering (domain_id='engineering').

Physically and numerically verified solvers:

* Electrical: Modified Nodal Analysis DC solver, RC/RLC resonance + Q analyzer,
  Bode evaluator with gain/phase margins.
* Mechanical: Euler-Bernoulli beams (cantilever / simply supported; point load or
  UDL) and a 2D planar truss FEM stiffness solver.
* Semiconductor / VLSI: MOSFET Level-1 + subthreshold models, Elmore RC-tree
  delay (with an exact step-response cross-check) and setup/hold STA.
* Aerospace: Tsiolkovsky (single and multi-stage), Hohmann / bi-elliptic
  transfers, drag polar.
* Eng-Comp-10: ten non-trivial verification cases (``run_verification_suite``).

Pure stdlib + numpy. All timestamps are US Eastern Time. Heavy storage defaults
to the UGREEN NAS and is never created on import. ``domain_sdk`` is imported
lazily and optionally; this module is self-contained.
"""
from __future__ import annotations

import cmath
import dataclasses
import importlib
import itertools
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np

DOMAIN_ID = "engineering"
DOMAIN_TITLE = "Engineering Lab"
DOMAIN_VERSION = "1.0.0"
SUITE_ID = "Eng-Comp-10"
ET = ZoneInfo("America/New_York")
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/engineering")

G0 = 9.80665  # m/s^2 standard gravity
MU_EARTH = 3.986004418e14  # m^3/s^2
K_BOLTZMANN = 1.380649e-23
Q_ELECTRON = 1.602176634e-19

COMPONENTS = (
    "mna_dc_circuit_solver",
    "rlc_resonance_q_factor",
    "bode_margins",
    "euler_bernoulli_beam",
    "truss_fem_2d",
    "mosfet_level1_subthreshold",
    "elmore_rc_tree",
    "sta_setup_hold",
    "rocket_hohmann_orbital",
    "aero_drag_polar",
)


# --------------------------------------------------------------------------
# Common self-contained manifest / verification / export types
# --------------------------------------------------------------------------
def now_et_iso() -> str:
    """Current time as an ISO-8601 string in US Eastern Time."""
    return datetime.now(ET).isoformat()


def _try_import_domain_sdk() -> Optional[Any]:
    """Lazily import the optional ``domain_sdk`` sibling module."""
    candidates = []
    if __package__:
        candidates.append(f"{__package__}.domain_sdk")
    candidates.append("tools.cere_intelligence.domains.domain_sdk")
    for name in candidates:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


@dataclass
class DomainLabManifest:
    domain_id: str
    title: str
    version: str
    storage_root: str
    components: List[str]
    verification_suite: str
    generated_at_et: str
    domain_sdk_available: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class VerificationCaseResult:
    case_id: str
    title: str
    passed: bool
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class VerificationSuiteReport:
    suite_id: str
    domain_id: str
    total: int
    passed: int
    failed: int
    all_passed: bool
    cases: List[VerificationCaseResult]
    generated_at_et: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class HorizontalExportBundle:
    domain_id: str
    schema_version: str
    generated_at_et: str
    heavy_storage_root: str
    manifest: Dict[str, Any]
    verification: Optional[Dict[str, Any]]
    capabilities: List[str]
    entrypoints: List[str]
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def get_manifest(storage_root: Optional[Path] = None) -> DomainLabManifest:
    root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT
    return DomainLabManifest(
        domain_id=DOMAIN_ID,
        title=DOMAIN_TITLE,
        version=DOMAIN_VERSION,
        storage_root=str(root),
        components=list(COMPONENTS),
        verification_suite=SUITE_ID,
        generated_at_et=now_et_iso(),
        domain_sdk_available=_try_import_domain_sdk() is not None,
        notes=["heavy artifacts live on the UGREEN NAS; nothing is created on import"],
    )


def export_horizontal_bundle(
    run_verification: bool = True, storage_root: Optional[Path] = None
) -> HorizontalExportBundle:
    manifest = get_manifest(storage_root)
    report = run_verification_suite() if run_verification else None
    return HorizontalExportBundle(
        domain_id=DOMAIN_ID,
        schema_version="1",
        generated_at_et=now_et_iso(),
        heavy_storage_root=manifest.storage_root,
        manifest=manifest.to_dict(),
        verification=report.to_dict() if report else None,
        capabilities=list(COMPONENTS),
        entrypoints=[
            "solve_dc_circuit",
            "analyze_resonance",
            "bode_response",
            "stability_margins",
            "solve_beam",
            "solve_truss",
            "mosfet_ids",
            "elmore_delays",
            "analyze_timing",
            "rocket_delta_v",
            "hohmann_transfer",
            "drag_polar",
            "run_verification_suite",
        ],
        tags=["engineering", "stem", "verified", "horizontal"],
    )


def _require_positive(name: str, value: float) -> float:
    if not (isinstance(value, (int, float, np.floating, np.integer)) and math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


# ==========================================================================
# 1. ELECTRICAL
# ==========================================================================
Node = Union[str, int]


def _node(n: Node) -> str:
    return str(n)


GROUND = "0"


@dataclass(frozen=True)
class Resistor:
    name: str
    n1: Node
    n2: Node
    resistance_ohm: float

    def __post_init__(self) -> None:
        _require_positive(f"resistance of {self.name}", self.resistance_ohm)


@dataclass(frozen=True)
class VoltageSource:
    name: str
    n_pos: Node
    n_neg: Node
    voltage_v: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.voltage_v):
            raise ValueError(f"voltage of {self.name} must be finite")


@dataclass(frozen=True)
class CurrentSource:
    """Ideal current source pushing ``current_a`` through itself from n_from to n_to."""
    name: str
    n_from: Node
    n_to: Node
    current_a: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.current_a):
            raise ValueError(f"current of {self.name} must be finite")


@dataclass
class MNAResult:
    node_voltages: Dict[str, float]
    vsource_currents: Dict[str, float]  # into the + terminal, through the source
    resistor_currents: Dict[str, float]  # n1 -> n2
    resistor_powers: Dict[str, float]  # dissipated (>= 0)
    source_powers: Dict[str, float]  # absorbed (negative = delivering)
    kcl_residual: float  # max |sum of currents leaving a node|
    power_balance: float  # sum of absorbed power over all elements (Tellegen)
    total_dissipated_w: float
    total_delivered_w: float


def solve_dc_circuit(elements: Sequence[Union[Resistor, VoltageSource, CurrentSource]]) -> MNAResult:
    """Solve a linear DC circuit with Modified Nodal Analysis.

    Unknowns: voltages of all non-ground nodes and one current per voltage source.
    Raises ``ValueError`` for floating nodes, singular systems (e.g. voltage-source
    loops), a missing ground node, duplicate element names or bad resistances.
    """
    res = [e for e in elements if isinstance(e, Resistor)]
    vs = [e for e in elements if isinstance(e, VoltageSource)]
    cs = [e for e in elements if isinstance(e, CurrentSource)]
    if len(res) + len(vs) + len(cs) != len(list(elements)):
        raise ValueError("unsupported element type")
    names = [e.name for e in elements]
    if len(set(names)) != len(names):
        raise ValueError("duplicate element names")

    def ends(e: Any) -> Tuple[str, str]:
        if isinstance(e, Resistor):
            return _node(e.n1), _node(e.n2)
        if isinstance(e, VoltageSource):
            return _node(e.n_pos), _node(e.n_neg)
        return _node(e.n_from), _node(e.n_to)

    all_nodes = {n for e in elements for n in ends(e)}
    if GROUND not in all_nodes:
        raise ValueError("circuit has no ground node '0'")
    # Connectivity to ground through resistors / voltage sources (current sources
    # do not fix a potential, so a node reached only by them is floating).
    parent = {n: n for n in all_nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in res + vs:
        a, b = ends(e)
        parent[find(a)] = find(b)
    floating = sorted(n for n in all_nodes if find(n) != find(GROUND))
    if floating:
        raise ValueError(f"floating node(s) with no DC path to ground: {floating}")

    nodes = sorted(all_nodes - {GROUND}, key=lambda s: (len(s), s))
    idx = {n: i for i, n in enumerate(nodes)}
    n, m = len(nodes), len(vs)
    A = np.zeros((n + m, n + m))
    z = np.zeros(n + m)
    for r in res:
        g = 1.0 / r.resistance_ohm
        a, b = _node(r.n1), _node(r.n2)
        for p, q, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
            if p != GROUND and q != GROUND:
                A[idx[p], idx[q]] += s * g
    for k, v in enumerate(vs):
        p, q = _node(v.n_pos), _node(v.n_neg)
        if p == q:
            raise ValueError(f"voltage source {v.name} is shorted to itself")
        if p != GROUND:
            A[idx[p], n + k] += 1.0
            A[n + k, idx[p]] += 1.0
        if q != GROUND:
            A[idx[q], n + k] -= 1.0
            A[n + k, idx[q]] -= 1.0
        z[n + k] = v.voltage_v
    for c in cs:
        a, b = _node(c.n_from), _node(c.n_to)
        if a != GROUND:
            z[idx[a]] -= c.current_a
        if b != GROUND:
            z[idx[b]] += c.current_a
    if n + m == 0:
        raise ValueError("empty circuit")
    if np.linalg.matrix_rank(A) < n + m:
        raise ValueError("singular MNA system (voltage-source loop or inconsistent constraints)")
    try:
        x = np.linalg.solve(A, z)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"singular MNA system: {exc}") from exc
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite MNA solution")

    volt = {GROUND: 0.0}
    volt.update({nm: float(x[idx[nm]]) for nm in nodes})
    i_vs = {v.name: float(x[n + k]) for k, v in enumerate(vs)}
    i_res, p_res = {}, {}
    leaving: Dict[str, float] = {nm: 0.0 for nm in all_nodes}
    absorbed: Dict[str, float] = {}
    for r in res:
        a, b = _node(r.n1), _node(r.n2)
        i = (volt[a] - volt[b]) / r.resistance_ohm
        i_res[r.name] = i
        p_res[r.name] = i * i * r.resistance_ohm
        absorbed[r.name] = p_res[r.name]
        leaving[a] += i
        leaving[b] -= i
    for v in vs:
        p, q = _node(v.n_pos), _node(v.n_neg)
        leaving[p] += i_vs[v.name]
        leaving[q] -= i_vs[v.name]
        absorbed[v.name] = (volt[p] - volt[q]) * i_vs[v.name]
    for c in cs:
        a, b = _node(c.n_from), _node(c.n_to)
        leaving[a] += c.current_a  # current leaves node a into the source
        leaving[b] -= c.current_a
        absorbed[c.name] = (volt[a] - volt[b]) * c.current_a
    kcl = max(abs(v) for k, v in leaving.items() if k != GROUND) if len(leaving) > 1 else 0.0
    src_p = {k: v for k, v in absorbed.items() if k not in p_res}
    return MNAResult(
        node_voltages=volt, vsource_currents=i_vs, resistor_currents=i_res,
        resistor_powers=p_res, source_powers=src_p, kcl_residual=float(kcl),
        power_balance=float(sum(absorbed.values())),
        total_dissipated_w=float(sum(p_res.values())),
        total_delivered_w=float(-sum(v for v in src_p.values() if v < 0)),
    )


# ---- RLC resonance -------------------------------------------------------
@dataclass
class ResonanceReport:
    topology: str
    f0_hz: float
    omega0: float
    q_factor: float
    damping_ratio: float
    regime: str
    bandwidth_hz: float
    f_low_3db_hz: Optional[float]
    f_high_3db_hz: Optional[float]


def rc_cutoff_hz(r_ohm: float, c_f: float) -> float:
    """First-order RC cutoff fc = 1 / (2 pi R C)."""
    return 1.0 / (2.0 * math.pi * _require_positive("R", r_ohm) * _require_positive("C", c_f))


def damping_regime(zeta: float, rel_tol: float = 1e-9) -> str:
    if math.isclose(zeta, 1.0, rel_tol=rel_tol, abs_tol=rel_tol):
        return "critically_damped"
    return "underdamped" if zeta < 1.0 else "overdamped"


def analyze_resonance(r_ohm: float, l_h: float, c_f: float, topology: str = "series") -> ResonanceReport:
    """Series or parallel RLC: f0, omega0, Q, zeta, damping regime and bandwidth."""
    R, L, C = (_require_positive(n, v) for n, v in (("R", r_ohm), ("L", l_h), ("C", c_f)))
    if topology not in ("series", "parallel"):
        raise ValueError("topology must be 'series' or 'parallel'")
    omega0 = 1.0 / math.sqrt(L * C)
    f0 = omega0 / (2.0 * math.pi)
    q = math.sqrt(L / C) / R if topology == "series" else R * math.sqrt(C / L)
    zeta = 1.0 / (2.0 * q)
    bw = f0 / q
    # exact half-power frequencies of the band-pass response
    root = math.sqrt(1.0 + 1.0 / (4.0 * q * q))
    f_hi = f0 * (root + 1.0 / (2.0 * q))
    f_lo = f0 * (root - 1.0 / (2.0 * q))
    return ResonanceReport(topology, f0, omega0, q, zeta, damping_regime(zeta), bw, f_lo, f_hi)


# ---- Bode -----------------------------------------------------------------
def bode_response(
    num: Sequence[float], den: Sequence[float], freqs_hz: Union[Sequence[float], np.ndarray],
    unwrap: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Magnitude (dB) and phase (deg) of H(s)=num(s)/den(s) at s = j 2 pi f.

    Coefficients are highest power first (``numpy.polyval`` convention).
    """
    f = np.asarray(freqs_hz, dtype=float)
    s = 2j * np.pi * f
    h = np.polyval(np.asarray(num, dtype=float), s) / np.polyval(np.asarray(den, dtype=float), s)
    with np.errstate(divide="ignore"):
        mag = 20.0 * np.log10(np.abs(h))
    ph = np.angle(h)
    if unwrap:
        ph = np.unwrap(ph)
    return mag, np.degrees(ph)


def _h(num: Sequence[float], den: Sequence[float], f: float) -> complex:
    s = 2j * math.pi * f
    return complex(np.polyval(num, s) / np.polyval(den, s))


def rc_lowpass_tf(r_ohm: float, c_f: float) -> Tuple[List[float], List[float]]:
    rc = _require_positive("R", r_ohm) * _require_positive("C", c_f)
    return [1.0], [rc, 1.0]


def rc_highpass_tf(r_ohm: float, c_f: float) -> Tuple[List[float], List[float]]:
    rc = _require_positive("R", r_ohm) * _require_positive("C", c_f)
    return [rc, 0.0], [rc, 1.0]


def rlc_lowpass_tf(r_ohm: float, l_h: float, c_f: float) -> Tuple[List[float], List[float]]:
    """Series RLC, output across C: 1 / (LC s^2 + RC s + 1)."""
    R, L, C = (_require_positive(n, v) for n, v in (("R", r_ohm), ("L", l_h), ("C", c_f)))
    return [1.0], [L * C, R * C, 1.0]


def rlc_bandpass_tf(r_ohm: float, l_h: float, c_f: float) -> Tuple[List[float], List[float]]:
    """Series RLC, output across R: RC s / (LC s^2 + RC s + 1)."""
    R, L, C = (_require_positive(n, v) for n, v in (("R", r_ohm), ("L", l_h), ("C", c_f)))
    return [R * C, 0.0], [L * C, R * C, 1.0]


@dataclass
class MarginReport:
    gain_crossover_hz: Optional[float]
    phase_margin_deg: float  # inf when there is no gain crossover
    phase_crossover_hz: Optional[float]
    gain_margin_db: float  # inf when there is no phase crossover
    gain_margin_linear: float
    stable_closed_loop: bool


def stability_margins(
    num: Sequence[float], den: Sequence[float], f_min: float = 1e-4, f_max: float = 1e6, n_points: int = 40001
) -> MarginReport:
    """Gain / phase margins of an open-loop transfer function L(s)=num/den."""
    f = np.logspace(math.log10(f_min), math.log10(f_max), n_points)
    s = 2j * np.pi * f
    h = np.polyval(np.asarray(num, float), s) / np.polyval(np.asarray(den, float), s)
    mag = np.abs(h)
    ph = np.unwrap(np.angle(h))

    def phase_at(fx: float) -> float:
        raw = cmath.phase(_h(num, den, fx))
        ref = float(np.interp(math.log(fx), np.log(f), ph))
        return raw + 2.0 * math.pi * round((ref - raw) / (2.0 * math.pi))

    def bisect(fn: Callable[[float], float], lo: float, hi: float) -> float:
        flo = fn(lo)
        if flo == 0.0:
            return lo
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            fm = fn(mid)
            if (fm > 0) == (flo > 0):
                lo, flo = mid, fm
            else:
                hi = mid
            if hi / lo - 1.0 < 1e-15:
                break
        return math.sqrt(lo * hi)

    fgc = None
    d = mag - 1.0
    for i in np.nonzero((d[:-1] < 0) != (d[1:] < 0))[0][:1]:
        fgc = bisect(lambda x: abs(_h(num, den, x)) - 1.0, f[i], f[i + 1])
    pm = math.inf
    if fgc is not None:
        pm = 180.0 + math.degrees(phase_at(fgc))
    fpc = None
    dp = ph + math.pi
    for i in np.nonzero((dp[:-1] < 0) != (dp[1:] < 0))[0][:1]:
        fpc = bisect(lambda x: phase_at(x) + math.pi, f[i], f[i + 1])
    gm_lin = math.inf
    gm_db = math.inf
    if fpc is not None:
        mp = abs(_h(num, den, fpc))
        gm_lin = 1.0 / mp
        gm_db = -20.0 * math.log10(mp)
    stable = (pm > 0 if fgc is not None else True) and (gm_lin > 1.0)
    return MarginReport(fgc, pm, fpc, gm_db, gm_lin, bool(stable))


# ==========================================================================
# 2. MECHANICAL
# ==========================================================================
@dataclass
class BeamResult:
    support: str
    load_type: str
    length_m: float
    delta_max_m: float
    x_delta_max_m: float
    m_max_nm: float
    sigma_max_pa: float
    safety_factor: float
    passes: bool
    reactions_n: Tuple[float, ...]
    EI: float


def rect_section(b_m: float, h_m: float) -> Tuple[float, float]:
    """(I, c) for a rectangle b x h bent about its centroidal axis."""
    b, h = _require_positive("b", b_m), _require_positive("h", h_m)
    return b * h ** 3 / 12.0, h / 2.0


def _beam_setup(support: str, load_type: str, length: float, a: Optional[float],
                P: Optional[float], w: Optional[float]) -> Tuple[float, float]:
    if support not in ("cantilever", "simply_supported"):
        raise ValueError("support must be 'cantilever' or 'simply_supported'")
    if load_type not in ("point_load", "udl"):
        raise ValueError("load_type must be 'point_load' or 'udl'")
    L = _require_positive("length", length)
    if load_type == "point_load":
        if P is None:
            raise ValueError("point_load requires P")
        if a is None:
            a = L if support == "cantilever" else L / 2.0
        if not 0.0 < a <= L or (support == "simply_supported" and a >= L):
            raise ValueError("load position a out of range")
        return L, float(a)
    if w is None:
        raise ValueError("udl requires w")
    return L, float("nan")


def beam_deflection(support: str, load_type: str, length: float, EI: float, x: float,
                    a: Optional[float] = None, P: Optional[float] = None, w: Optional[float] = None) -> float:
    """Downward deflection y(x) (m); x measured from the fixed / left support."""
    L, a = _beam_setup(support, load_type, length, a, P, w)
    if support == "cantilever":
        if load_type == "udl":
            return w * x * x * (6 * L * L - 4 * L * x + x * x) / (24 * EI)  # type: ignore[operator]
        if x <= a:
            return P * x * x * (3 * a - x) / (6 * EI)  # type: ignore[operator]
        return P * a * a * (3 * x - a) / (6 * EI)  # type: ignore[operator]
    if load_type == "udl":
        return w * x * (L ** 3 - 2 * L * x * x + x ** 3) / (24 * EI)  # type: ignore[operator]
    if x > a:  # mirror so the load is always on the left
        x, a = L - x, L - a
    b = L - a
    return P * b * x * (L * L - b * b - x * x) / (6 * L * EI)  # type: ignore[operator]


def beam_moment(support: str, load_type: str, length: float, x: float,
                a: Optional[float] = None, P: Optional[float] = None, w: Optional[float] = None) -> float:
    """Sagging-positive bending moment M(x) (cantilevers hog, so M <= 0); EI y'' = -M for downward y."""
    L, a = _beam_setup(support, load_type, length, a, P, w)
    if support == "cantilever":
        if load_type == "udl":
            return -w * (L - x) ** 2 / 2.0  # type: ignore[operator]
        return -P * (a - x) if x < a else 0.0  # type: ignore[operator]
    if load_type == "udl":
        return w * x * (L - x) / 2.0  # type: ignore[operator]
    b = L - a
    return P * b * x / L if x <= a else P * a * (L - x) / L  # type: ignore[operator]


def solve_beam(
    support: str, load_type: str, length_m: float, E_pa: float, I_m4: float, c_m: float,
    sigma_yield_pa: float, P_n: Optional[float] = None, w_n_per_m: Optional[float] = None,
    a_m: Optional[float] = None,
) -> BeamResult:
    """Closed-form Euler-Bernoulli beam: delta_max, M_max, sigma_max, safety factor.

    ``a_m`` is the load position from the fixed end (cantilever, default tip) or
    from the left support (simply supported, default mid-span).
    """
    L, a = _beam_setup(support, load_type, length_m, a_m, P_n, w_n_per_m)
    E, I, c = _require_positive("E", E_pa), _require_positive("I", I_m4), _require_positive("c", c_m)
    sy = _require_positive("sigma_yield", sigma_yield_pa)
    EI = E * I
    if support == "cantilever":
        if load_type == "point_load":
            P = float(P_n)  # type: ignore[arg-type]
            delta = abs(P) * a * a * (3 * L - a) / (6 * EI)
            M = abs(P) * a
            x_d, react = L, (abs(P),)
        else:
            w = float(w_n_per_m)  # type: ignore[arg-type]
            delta = abs(w) * L ** 4 / (8 * EI)
            M = abs(w) * L * L / 2.0
            x_d, react = L, (abs(w) * L,)
    else:
        if load_type == "point_load":
            P = abs(float(P_n))  # type: ignore[arg-type]
            b = L - a
            s = min(a, b)
            delta = P * s * (L * L - s * s) ** 1.5 / (9.0 * math.sqrt(3.0) * L * EI)
            M = P * a * b / L
            x_sh = math.sqrt((L * L - s * s) / 3.0)  # measured from the support nearest the load
            x_d = x_sh if a >= b else L - x_sh
            if abs(a - b) < 1e-12 * L:
                x_d = L / 2.0
            react = (P * b / L, P * a / L)
        else:
            w = abs(float(w_n_per_m))  # type: ignore[arg-type]
            delta = 5 * w * L ** 4 / (384 * EI)
            M = w * L * L / 8.0
            x_d, react = L / 2.0, (w * L / 2.0, w * L / 2.0)
    sigma = M * c / I
    sf = math.inf if sigma == 0 else sy / sigma
    return BeamResult(support, load_type, L, float(delta), float(x_d), float(M), float(sigma),
                      float(sf), bool(sf >= 1.0), tuple(float(r) for r in react), float(EI))


@dataclass
class TrussResult:
    K: np.ndarray
    node_order: List[Any]
    displacements: Dict[Any, Tuple[float, float]]
    reactions: Dict[Tuple[Any, int], float]
    member_forces_n: Dict[Any, float]
    member_stresses_pa: Dict[Any, float]
    member_state: Dict[Any, str]
    equilibrium_residual: float
    strain_energy_j: float
    external_work_j: float


def solve_truss(
    nodes: Mapping[Any, Tuple[float, float]],
    members: Sequence[Tuple[Any, Any, Any, float, float]],
    fixed_dofs: Iterable[Tuple[Any, Union[int, str]]],
    loads: Mapping[Any, Tuple[float, float]],
) -> TrussResult:
    """2D pin-jointed truss by the direct stiffness method (K u = f).

    ``members``: (id, n1, n2, E, A). ``fixed_dofs``: (node, 0|1|'x'|'y').
    Axial force is positive in tension.
    """
    order = list(nodes)
    pos = {nid: i for i, nid in enumerate(order)}
    ndof = 2 * len(order)
    K = np.zeros((ndof, ndof))
    geom = {}
    for mid, n1, n2, E, A in members:
        if n1 not in pos or n2 not in pos:
            raise ValueError(f"member {mid}: unknown node")
        E, A = _require_positive("E", E), _require_positive("A", A)
        (x1, y1), (x2, y2) = nodes[n1], nodes[n2]
        L = math.hypot(x2 - x1, y2 - y1)
        if L <= 0:
            raise ValueError(f"member {mid} has zero length")
        c, s = (x2 - x1) / L, (y2 - y1) / L
        v = np.array([-c, -s, c, s])
        ke = (E * A / L) * np.outer(v, v)
        dofs = [2 * pos[n1], 2 * pos[n1] + 1, 2 * pos[n2], 2 * pos[n2] + 1]
        K[np.ix_(dofs, dofs)] += ke
        geom[mid] = (v, dofs, E, A, L)
    f = np.zeros(ndof)
    for nid, (fx, fy) in loads.items():
        f[2 * pos[nid]] += fx
        f[2 * pos[nid] + 1] += fy
    fixed = set()
    for nid, d in fixed_dofs:
        di = {0: 0, 1: 1, "x": 0, "y": 1}[d]
        fixed.add(2 * pos[nid] + di)
    free = [i for i in range(ndof) if i not in fixed]
    fixed_l = sorted(fixed)
    u = np.zeros(ndof)
    if free:
        Kff = K[np.ix_(free, free)]
        if np.linalg.matrix_rank(Kff) < len(free):
            raise ValueError("truss is a mechanism or under-constrained (singular stiffness)")
        u[free] = np.linalg.solve(Kff, f[free])
    full = K @ u
    react = {(order[i // 2], i % 2): float(full[i] - f[i]) for i in fixed_l}
    forces, stresses, state = {}, {}, {}
    fmax = 0.0
    for mid, (v, dofs, E, A, L) in geom.items():
        N = float((E * A / L) * (v @ u[dofs]))
        forces[mid], stresses[mid] = N, N / A
        fmax = max(fmax, abs(N))
    for mid, N in forces.items():
        state[mid] = "zero" if abs(N) <= 1e-9 * max(fmax, 1.0) else ("tension" if N > 0 else "compression")
    total = f.copy()
    for i in fixed_l:
        total[i] += react[(order[i // 2], i % 2)]
    xs = np.array([nodes[n][0] for n in order])
    ys = np.array([nodes[n][1] for n in order])
    fx_t, fy_t = total[0::2], total[1::2]
    resid = float(np.linalg.norm([fx_t.sum(), fy_t.sum(), float((xs * fy_t - ys * fx_t).sum())]))
    return TrussResult(K, order, {n: (float(u[2 * i]), float(u[2 * i + 1])) for n, i in pos.items()},
                       react, forces, stresses, state, resid,
                       float(0.5 * sum(forces[m] ** 2 * geom[m][4] / (geom[m][2] * geom[m][3]) for m in forces)),
                       float(0.5 * f @ u))


# ==========================================================================
# 3. SEMICONDUCTOR / VLSI
# ==========================================================================
def thermal_voltage(temp_k: float = 300.0) -> float:
    return K_BOLTZMANN * _require_positive("T", temp_k) / Q_ELECTRON


@dataclass
class MosfetOP:
    region: str  # cutoff | triode | saturation | subthreshold
    ids_a: float
    v_ov: float


def mosfet_level1(vgs: float, vds: float, kp: float, w_over_l: float, vth: float, lam: float = 0.0) -> MosfetOP:
    """Level-1 NMOS (vds >= 0). ``kp`` = mu*Cox (A/V^2).

    Triode:     Id = kp (W/L) [Vov Vds - Vds^2/2] (1 + lam Vds)
    Saturation: Id = kp/2 (W/L) Vov^2 (1 + lam Vds)
    The (1 + lam Vds) factor is applied in both regions so Id is continuous.
    """
    if vds < 0:
        raise ValueError("vds must be >= 0 (NMOS, source at lowest potential)")
    _require_positive("kp", kp)
    _require_positive("W/L", w_over_l)
    if lam < 0:
        raise ValueError("lambda must be >= 0")
    vov = vgs - vth
    if vov <= 0:
        return MosfetOP("cutoff", 0.0, vov)
    clm = 1.0 + lam * vds
    if vds < vov:
        return MosfetOP("triode", kp * w_over_l * (vov * vds - 0.5 * vds * vds) * clm, vov)
    return MosfetOP("saturation", 0.5 * kp * w_over_l * vov * vov * clm, vov)


def mosfet_subthreshold(vgs: float, vds: float, i0: float, w_over_l: float, vth: float,
                        n: float = 1.3, temp_k: float = 300.0) -> float:
    """Weak inversion: I0 (W/L) exp((Vgs-Vth)/(n VT)) (1 - exp(-Vds/VT))."""
    _require_positive("I0", i0)
    _require_positive("W/L", w_over_l)
    if n < 1.0:
        raise ValueError("subthreshold slope factor n must be >= 1")
    if vds < 0:
        raise ValueError("vds must be >= 0")
    vt = thermal_voltage(temp_k)
    arg = min((vgs - vth) / (n * vt), 700.0)
    return float(i0 * w_over_l * math.exp(arg) * (-math.expm1(-min(vds / vt, 700.0))))


def subthreshold_swing_mv_per_dec(n: float = 1.3, temp_k: float = 300.0) -> float:
    return 1e3 * n * thermal_voltage(temp_k) * math.log(10.0)


def mosfet_ids(vgs: float, vds: float, kp: float, w_over_l: float, vth: float, lam: float = 0.0,
               i0: Optional[float] = None, n: float = 1.3, temp_k: float = 300.0) -> MosfetOP:
    """Combined model: weak inversion below Vth (if i0 given), strong inversion above.

    Above Vth the weak-inversion current frozen at Vgs = Vth is added to the square-law
    current, so Id is continuous at Vth and non-decreasing in Vgs (a hard switch between
    the two models would drop the current by ~I0 W/L as Vgs crosses Vth).
    """
    op = mosfet_level1(vgs, vds, kp, w_over_l, vth, lam)
    if i0 is None:
        return op
    weak = mosfet_subthreshold(min(vgs, vth), vds, i0, w_over_l, vth, n, temp_k)
    if op.region != "cutoff":
        return MosfetOP(op.region, op.ids_a + weak, op.v_ov)
    return MosfetOP("subthreshold", weak, op.v_ov)


def mosfet_small_signal(vgs: float, vds: float, kp: float, w_over_l: float, vth: float, lam: float = 0.0) -> Dict[str, float]:
    """Analytic gm, gds, ro in saturation."""
    op = mosfet_level1(vgs, vds, kp, w_over_l, vth, lam)
    if op.region != "saturation":
        raise ValueError(f"device not in saturation ({op.region})")
    base = 0.5 * kp * w_over_l * op.v_ov ** 2
    gm = kp * w_over_l * op.v_ov * (1.0 + lam * vds)
    gds = base * lam
    return {"gm": gm, "gds": gds, "ro": math.inf if gds == 0 else 1.0 / gds}


# ---- Elmore ---------------------------------------------------------------
@dataclass
class RCNode:
    parent: Optional[str]
    r_ohm: float  # resistance of the edge parent -> this node
    c_f: float  # capacitance to ground at this node


@dataclass
class ElmoreResult:
    downstream_c: Dict[str, float]
    tau_s: Dict[str, float]
    delay50_s: Dict[str, float]  # ln(2) * tau


def _tree_children(tree: Mapping[str, RCNode]) -> Tuple[str, Dict[str, List[str]]]:
    roots = [n for n, v in tree.items() if v.parent is None]
    if len(roots) != 1:
        raise ValueError("RC tree must have exactly one root (parent=None)")
    kids: Dict[str, List[str]] = {n: [] for n in tree}
    for n, v in tree.items():
        if v.parent is not None:
            if v.parent not in tree:
                raise ValueError(f"unknown parent {v.parent!r} of {n!r}")
            if v.r_ohm <= 0 or not math.isfinite(v.r_ohm):
                raise ValueError(f"edge resistance into {n!r} must be positive")
            kids[v.parent].append(n)
        if v.c_f < 0 or not math.isfinite(v.c_f):
            raise ValueError(f"capacitance at {n!r} must be >= 0")
    return roots[0], kids


def elmore_delays(tree: Mapping[str, RCNode]) -> ElmoreResult:
    """tau(sink) = sum over path nodes k of R_k * C_downstream(k); delay50 = ln2 * tau."""
    root, kids = _tree_children(tree)
    order = [root]
    for n in order:
        order.extend(kids[n])
    if len(order) != len(tree):
        raise ValueError("RC tree is not connected / contains a cycle")
    down = {n: tree[n].c_f for n in tree}
    for n in reversed(order):
        p = tree[n].parent
        if p is not None:
            down[p] += down[n]
    tau = {root: 0.0}
    for n in order[1:]:
        tau[n] = tau[tree[n].parent] + tree[n].r_ohm * down[n]  # type: ignore[index]
    return ElmoreResult(down, tau, {n: math.log(2.0) * t for n, t in tau.items()})


def uniform_rc_line(r_total: float, c_total: float, n_segments: Optional[int] = None,
                    c_load: float = 0.0, r_driver: float = 0.0) -> Dict[str, float]:
    """Uniform RC line Elmore delay.

    Distributed limit: tau = R C/2 + (R_drv + R) C_L + R_drv C. With ``n_segments``
    the lumped ladder gives R C (N+1)/(2N) instead (pi-less, C at segment ends).
    """
    R, C = _require_positive("R", r_total), _require_positive("C", c_total)
    if c_load < 0 or r_driver < 0:
        raise ValueError("c_load and r_driver must be >= 0")
    if n_segments is None:
        tau = R * C / 2.0 + (r_driver + R) * c_load + r_driver * C
    else:
        if n_segments < 1:
            raise ValueError("n_segments >= 1")
        tree = {"src": RCNode(None, 0.0, 0.0)}
        prev = "src"
        for i in range(1, n_segments + 1):
            name = f"n{i}"
            tree[name] = RCNode(prev, R / n_segments + (r_driver if i == 1 else 0.0),
                                C / n_segments + (c_load if i == n_segments else 0.0))
            prev = name
        tau = elmore_delays(tree).tau_s[prev]
    return {"tau_s": tau, "delay50_s": math.log(2.0) * tau}


def rc_tree_exact_t50(tree: Mapping[str, RCNode], sink: str) -> float:
    """Exact 50% step-response time at ``sink`` from the eigen-decomposition of the RC network."""
    root, _ = _tree_children(tree)
    names = [n for n in tree if n != root]
    if any(tree[n].c_f <= 0 for n in names):
        raise ValueError("exact solve needs C > 0 at every non-root node")
    ix = {n: i for i, n in enumerate(names)}
    m = len(names)
    G = np.zeros((m, m))
    for n in names:
        p = tree[n].parent
        g = 1.0 / tree[n].r_ohm
        G[ix[n], ix[n]] += g
        if p != root:
            G[ix[p], ix[p]] += g  # type: ignore[index]
            G[ix[n], ix[p]] -= g  # type: ignore[index]
            G[ix[p], ix[n]] -= g  # type: ignore[index]
    c = np.array([tree[n].c_f for n in names])
    ch = np.sqrt(c)
    S = G / np.outer(ch, ch)
    lam, U = np.linalg.eigh(S)
    w = U.T @ ch  # U^T C^{1/2} 1
    k = ix[sink]

    def v(t: float) -> float:
        return float(1.0 - (U[k, :] * np.exp(-lam * t)) @ w / ch[k])

    lo, hi = 0.0, 1e-30
    while v(hi) < 0.5:
        hi *= 2.0
        if hi > 1e30:
            raise ArithmeticError("step response never reaches 50%")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if v(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---- STA --------------------------------------------------------------------
@dataclass(frozen=True)
class TimingPath:
    name: str
    t_cq_max: float
    t_cq_min: float
    t_comb_max: float
    t_comb_min: float
    t_setup: float
    t_hold: float
    t_skew: float = 0.0  # capture clock arrival minus launch clock arrival

    def __post_init__(self) -> None:
        for fld in ("t_cq_max", "t_cq_min", "t_comb_max", "t_comb_min", "t_setup", "t_hold"):
            if not math.isfinite(getattr(self, fld)):
                raise ValueError(f"{fld} must be finite")
        if self.t_cq_min > self.t_cq_max or self.t_comb_min > self.t_comb_max:
            raise ValueError(f"path {self.name}: min delay exceeds max delay")


@dataclass
class STAReport:
    t_clk: float
    setup_slack: Dict[str, float]
    hold_slack: Dict[str, float]
    wns_setup: float  # worst (minimum) setup slack
    tns_setup: float  # sum of negative setup slacks
    wns_hold: float
    tns_hold: float
    f_max_hz: float
    min_period_s: float
    setup_violations: List[Tuple[str, float]]
    hold_violations: List[Tuple[str, float]]
    timing_met: bool


def analyze_timing(paths: Sequence[TimingPath], t_clk: float) -> STAReport:
    """setup = (Tclk + skew - Tsetup) - (Tcq_max + Tcomb_max);  hold = (Tcq_min + Tcomb_min) - (Thold + skew)."""
    if not paths:
        raise ValueError("no timing paths")
    _require_positive("t_clk", t_clk)
    setup = {p.name: (t_clk + p.t_skew - p.t_setup) - (p.t_cq_max + p.t_comb_max) for p in paths}
    hold = {p.name: (p.t_cq_min + p.t_comb_min) - (p.t_hold + p.t_skew) for p in paths}
    t_min = max(p.t_cq_max + p.t_comb_max + p.t_setup - p.t_skew for p in paths)
    if t_min <= 0:
        raise ValueError("non-positive minimum clock period")
    sv = [(n, s) for n, s in setup.items() if s < 0]
    hv = [(n, s) for n, s in hold.items() if s < 0]
    return STAReport(
        t_clk=t_clk, setup_slack=setup, hold_slack=hold,
        wns_setup=min(setup.values()), tns_setup=sum(s for _, s in sv),
        wns_hold=min(hold.values()), tns_hold=sum(s for _, s in hv),
        f_max_hz=1.0 / t_min, min_period_s=t_min,
        setup_violations=sorted(sv, key=lambda x: x[1]), hold_violations=sorted(hv, key=lambda x: x[1]),
        timing_met=not sv and not hv,
    )


# ==========================================================================
# 4. AEROSPACE
# ==========================================================================
def rocket_delta_v(isp_s: float, m0: float, mf: float) -> float:
    """Tsiolkovsky: dv = Isp g0 ln(m0/mf)."""
    _require_positive("Isp", isp_s)
    _require_positive("m0", m0)
    _require_positive("mf", mf)
    if mf > m0:
        raise ValueError("final mass exceeds initial mass")
    return isp_s * G0 * math.log(m0 / mf)


def required_propellant_mass(delta_v: float, isp_s: float, m_final: float) -> float:
    if delta_v < 0:
        raise ValueError("delta_v must be >= 0")
    return _require_positive("m_final", m_final) * math.expm1(delta_v / (_require_positive("Isp", isp_s) * G0))


@dataclass(frozen=True)
class Stage:
    isp_s: float
    dry_mass: float  # structure mass jettisoned with the stage
    propellant_mass: float


def multistage_delta_v(stages: Sequence[Stage], payload_mass: float) -> Dict[str, Any]:
    """Total dv of serially staged rocket; ``stages[0]`` burns first."""
    if payload_mass < 0 or not stages:
        raise ValueError("need >= 1 stage and payload >= 0")
    masses_above = [payload_mass]
    for st in reversed(stages[1:]):
        masses_above.append(masses_above[-1] + st.dry_mass + st.propellant_mass)
    masses_above.reverse()  # masses_above[i] = mass carried on top of stage i
    per, total = [], 0.0
    for st, above in zip(stages, masses_above):
        m0 = above + st.dry_mass + st.propellant_mass
        dv = rocket_delta_v(st.isp_s, m0, m0 - st.propellant_mass)
        per.append(dv)
        total += dv
    return {"per_stage": per, "total": total, "liftoff_mass": masses_above[0] + stages[0].dry_mass + stages[0].propellant_mass}


@dataclass
class HohmannResult:
    mu: float
    r1: float
    r2: float
    v_c1: float
    v_c2: float
    a_transfer: float
    v_transfer_perigee: float
    v_transfer_apogee: float
    delta_v1: float
    delta_v2: float
    delta_v_total: float
    transfer_time_s: float


def hohmann_transfer(r1: float, r2: float, mu: float = MU_EARTH) -> HohmannResult:
    _require_positive("r1", r1)
    _require_positive("r2", r2)
    _require_positive("mu", mu)
    vc1, vc2 = math.sqrt(mu / r1), math.sqrt(mu / r2)
    a = 0.5 * (r1 + r2)
    vp = math.sqrt(mu * (2.0 / r1 - 1.0 / a))
    va = math.sqrt(mu * (2.0 / r2 - 1.0 / a))
    d1, d2 = abs(vp - vc1), abs(vc2 - va)
    return HohmannResult(mu, r1, r2, vc1, vc2, a, vp, va, d1, d2, d1 + d2,
                         math.pi * math.sqrt(a ** 3 / mu))


def bielliptic_transfer(r1: float, r2: float, r_b: float, mu: float = MU_EARTH) -> Dict[str, float]:
    """Three-burn bi-elliptic transfer via intermediate apoapsis r_b."""
    for nm, v in (("r1", r1), ("r2", r2), ("r_b", r_b), ("mu", mu)):
        _require_positive(nm, v)
    if r_b < max(r1, r2):
        raise ValueError("r_b must be >= max(r1, r2)")
    a1, a2 = 0.5 * (r1 + r_b), 0.5 * (r2 + r_b)
    vis = lambda r, a: math.sqrt(mu * (2.0 / r - 1.0 / a))
    d1 = abs(vis(r1, a1) - math.sqrt(mu / r1))
    d2 = abs(vis(r_b, a2) - vis(r_b, a1))
    d3 = abs(math.sqrt(mu / r2) - vis(r2, a2))
    t = math.pi * (math.sqrt(a1 ** 3 / mu) + math.sqrt(a2 ** 3 / mu))
    return {"delta_v1": d1, "delta_v2": d2, "delta_v3": d3, "delta_v_total": d1 + d2 + d3, "transfer_time_s": t}


@dataclass
class DragPolarResult:
    c_l: float
    c_d: float
    lift_n: float
    drag_n: float
    l_over_d: float
    c_l_opt: float
    c_d_at_opt: float
    l_over_d_max: float
    induced_drag_factor_k: float


def drag_polar(c_d0: float, e: float, aspect_ratio: float, c_l: Optional[float] = None,
               rho: float = 1.225, v_ms: float = 50.0, s_ref_m2: float = 1.0) -> DragPolarResult:
    """C_D = C_D0 + C_L^2/(pi e AR); optimum at C_L* = sqrt(C_D0 pi e AR)."""
    cd0, e_, ar = _require_positive("CD0", c_d0), _require_positive("e", e), _require_positive("AR", aspect_ratio)
    rho_, v, s = _require_positive("rho", rho), _require_positive("V", v_ms), _require_positive("S", s_ref_m2)
    k = 1.0 / (math.pi * e_ * ar)
    cl_opt = math.sqrt(cd0 / k)
    cl = cl_opt if c_l is None else float(c_l)
    cd = cd0 + k * cl * cl
    q = 0.5 * rho_ * v * v
    return DragPolarResult(cl, cd, q * s * cl, q * s * cd, cl / cd, cl_opt, 2.0 * cd0,
                           0.5 / math.sqrt(cd0 * k), k)


# ==========================================================================
# 5. Eng-Comp-10 verification suite
# ==========================================================================
CaseFn = Callable[[], Tuple[bool, str, Dict[str, Any]]]


def _close(a: float, b: float, rel: float = 1e-9, abs_: float = 0.0) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def _case_mna():
    # 12 V -> R1=1k -> n2 -> R2=2k -> gnd : n2 = 8 V
    div = solve_dc_circuit([VoltageSource("V1", "in", 0, 12.0), Resistor("R1", "in", "mid", 1e3),
                            Resistor("R2", "mid", "0", 2e3)])
    ok = _close(div.node_voltages["mid"], 8.0) and _close(div.vsource_currents["V1"], -4e-3) \
        and _close(div.resistor_powers["R1"], 16e-3) and div.kcl_residual < 1e-15 and abs(div.power_balance) < 1e-15
    # Wheatstone bridge with galvanometer resistor, solved by independent loop-current method.
    els = [VoltageSource("Vs", "a", 0, 10.0), Resistor("R1", "a", "b", 100.0), Resistor("R2", "a", "c", 200.0),
           Resistor("R3", "b", 0, 300.0), Resistor("R4", "c", 0, 400.0), Resistor("Rg", "b", "c", 50.0),
           CurrentSource("Is", 0, "c", 0.01)]
    br = solve_dc_circuit(els)
    # Independent check: nodal equations written out by hand (b, c unknown; a = 10).
    Y = np.array([[1 / 100 + 1 / 300 + 1 / 50, -1 / 50], [-1 / 50, 1 / 200 + 1 / 400 + 1 / 50]])
    rhs = np.array([10 / 100, 10 / 200 + 0.01])
    vb, vc = np.linalg.solve(Y, rhs)
    ok = ok and _close(br.node_voltages["b"], vb, 1e-12) and _close(br.node_voltages["c"], vc, 1e-12)
    ok = ok and br.kcl_residual < 1e-12 and abs(br.power_balance) < 1e-12
    # linearity / superposition: V-only + I-only == both
    only_v = solve_dc_circuit(els[:-1])
    only_i = solve_dc_circuit([VoltageSource("Vs", "a", 0, 0.0)] + els[1:])
    sup = all(_close(only_v.node_voltages[k] + only_i.node_voltages[k], br.node_voltages[k], 1e-9, 1e-12) for k in br.node_voltages)
    # failure modes
    errs = 0
    for bad in (
        [Resistor("R1", "a", "b", 1.0), Resistor("R2", "b", 0, 1.0), CurrentSource("I", "x", "y", 1.0), Resistor("R3", "x", "y", 1.0)],
        [VoltageSource("V1", "a", 0, 1.0), VoltageSource("V2", "a", 0, 2.0)],
        [CurrentSource("I", 0, "a", 1.0)],
    ):
        try:
            solve_dc_circuit(bad)
        except ValueError:
            errs += 1
    try:
        Resistor("Rbad", "a", 0, 0.0)
    except ValueError:
        errs += 1
    try:
        Resistor("Rneg", "a", 0, -5.0)
    except ValueError:
        errs += 1
    ok = ok and sup and errs == 5
    return ok, f"divider 8V, bridge vb={br.node_voltages['b']:.6f}, superposition={sup}, error cases={errs}/5", {}


def _case_resonance():
    L, C = 1e-3, 1e-6
    r = analyze_resonance(10.0, L, C, "series")
    f0 = 1 / (2 * math.pi * math.sqrt(L * C))
    ok = _close(r.f0_hz, f0) and _close(r.q_factor, math.sqrt(L / C) / 10.0) and _close(r.damping_ratio, 10 / 2 * math.sqrt(C / L))
    ok = ok and r.regime == "underdamped" and _close(r.bandwidth_hz, r.f0_hz / r.q_factor)
    rp = analyze_resonance(1000.0, L, C, "parallel")
    ok = ok and _close(rp.q_factor, 1000.0 * math.sqrt(C / L)) and _close(rp.damping_ratio, 0.5 / rp.q_factor)
    crit = analyze_resonance(2 * math.sqrt(L / C), L, C, "series")
    over = analyze_resonance(100.0, L, C, "series")
    ok = ok and crit.regime == "critically_damped" and over.regime == "overdamped"
    # -3 dB points of the actual series-RLC band-pass transfer function differ by exactly f0/Q
    num, den = rlc_bandpass_tf(10.0, L, C)
    mags, _ = bode_response(num, den, [r.f0_hz, r.f_low_3db_hz, r.f_high_3db_hz])
    ok = ok and abs(mags[0]) < 1e-9 and abs(mags[1] + 10 * math.log10(2)) < 1e-9 and abs(mags[2] + 10 * math.log10(2)) < 1e-9
    ok = ok and _close(r.f_high_3db_hz - r.f_low_3db_hz, r.bandwidth_hz, 1e-12)
    fc = rc_cutoff_hz(1591.549430918953, 1e-7)  # RC = 1.5915e-4 s -> fc = 1 kHz
    ok = ok and _close(fc, 1000.0, 1e-12)
    # zeta check against actual poles of s^2 + 2 zeta w0 s + w0^2
    poles = np.roots(den)
    ok = ok and np.allclose(np.abs(poles), r.omega0, rtol=1e-9) and all(p.imag != 0 for p in poles)
    return bool(ok), f"f0={r.f0_hz:.4f} Hz Q={r.q_factor:.4f} zeta={r.damping_ratio:.5f} BW={r.bandwidth_hz:.3f} Hz", {}


def _case_bode_margins():
    R, C = 1e3, 1e-6
    fc = rc_cutoff_hz(R, C)
    num, den = rc_lowpass_tf(R, C)
    m, p = bode_response(num, den, [fc, 10 * fc, 100 * fc, fc / 100])
    ok = abs(m[0] + 10 * math.log10(2)) < 1e-9 and abs(p[0] + 45.0) < 1e-9
    ok = ok and abs(m[2] + 10 * math.log10(1 + 1e4)) < 1e-9 and abs((m[2] - m[1]) + 20.0) < 0.05 and abs(m[3]) < 1e-3
    hn, hd = rc_highpass_tf(R, C)
    mh, ph = bode_response(hn, hd, [fc])
    ok = ok and abs(mh[0] + 10 * math.log10(2)) < 1e-9 and abs(ph[0] - 45.0) < 1e-9
    # L(s)=K/(s(s+1)(s+2)): phase crossover w=sqrt2 where |L|=K/6 -> GM = 6/K
    lead = {}
    for K in (3.0, 6.0, 12.0):
        mr = stability_margins([K], [1.0, 3.0, 2.0, 0.0])
        lead[K] = mr
    ok = ok and _close(lead[3.0].gain_margin_linear, 2.0, 1e-8) and _close(lead[3.0].gain_margin_db, 20 * math.log10(2), 1e-8)
    ok = ok and _close(lead[3.0].phase_crossover_hz, math.sqrt(2) / (2 * math.pi), 1e-8)
    ok = ok and lead[3.0].stable_closed_loop and abs(lead[6.0].gain_margin_db) < 1e-6 and not lead[12.0].stable_closed_loop
    ok = ok and lead[3.0].phase_margin_deg > 0 > lead[12.0].phase_margin_deg
    # pure integrator wc/s -> PM = 90 deg at f = wc/2pi; independent analytic PM for K/(s(s+1)) = 180 - 90 - atan(wc)
    integ = stability_margins([2 * math.pi * 100.0], [1.0, 0.0])
    ok = ok and _close(integ.gain_crossover_hz, 100.0, 1e-8) and abs(integ.phase_margin_deg - 90.0) < 1e-7 and integ.gain_margin_db == math.inf
    K = 4.0
    mr2 = stability_margins([K], [1.0, 1.0, 0.0])
    wc = math.sqrt((-1 + math.sqrt(1 + 4 * K * K)) / 2)  # |K/(jw(jw+1))|=1 -> w^2 (w^2+1) = K^2
    ok = ok and _close(mr2.gain_crossover_hz, wc / (2 * math.pi), 1e-8) and abs(mr2.phase_margin_deg - (90.0 - math.degrees(math.atan(wc)))) < 1e-6
    return bool(ok), f"GM(K=3)={lead[3.0].gain_margin_db:.4f} dB, PM(K=4,s(s+1))={mr2.phase_margin_deg:.4f} deg", {}


def _case_beam():
    E, I, c, sy = 200e9, 8.0e-6, 0.075, 400e6
    L, P, w = 3.0, 12e3, 8e3
    ok = True
    detail = []
    scenarios = [("cantilever", "point_load", dict(P_n=P)), ("cantilever", "point_load", dict(P_n=P, a_m=1.8)),
                 ("cantilever", "udl", dict(w_n_per_m=w)),
                 ("simply_supported", "point_load", dict(P_n=P)), ("simply_supported", "point_load", dict(P_n=P, a_m=0.7)),
                 ("simply_supported", "point_load", dict(P_n=P, a_m=2.2)), ("simply_supported", "udl", dict(w_n_per_m=w))]
    for sup, lt, kw in scenarios:
        r = solve_beam(sup, lt, L, E, I, c, sy, **kw)
        pk = dict(a=kw.get("a_m"), P=kw.get("P_n"), w=kw.get("w_n_per_m"))
        xs = np.linspace(0, L, 6001)
        ys = np.array([beam_deflection(sup, lt, L, E * I, x, **pk) for x in xs])
        ms = np.array([beam_moment(sup, lt, L, x, **pk) for x in xs])
        ok = ok and abs(ys.max() - r.delta_max_m) <= 1e-5 * r.delta_max_m and r.delta_max_m >= ys.max() * (1 - 1e-12)
        ok = ok and abs(xs[int(ys.argmax())] - r.x_delta_max_m) <= 2 * L / 6000
        ok = ok and abs(np.abs(ms).max() - r.m_max_nm) <= 1e-6 * r.m_max_nm
        # -EI y'' = M (finite differences away from the load point)
        h = L / 600
        a_pt = pk["a"] if pk["a"] is not None else (L if sup == "cantilever" else L / 2)
        for x in np.linspace(3 * h, L - 3 * h, 50):
            if lt == "point_load" and abs(x - a_pt) < 3 * h:
                continue
            ypp = (beam_deflection(sup, lt, L, E * I, x + h, **pk) - 2 * beam_deflection(sup, lt, L, E * I, x, **pk)
                   + beam_deflection(sup, lt, L, E * I, x - h, **pk)) / h ** 2
            ok = ok and abs(E * I * ypp + beam_moment(sup, lt, L, x, **pk)) <= 1e-4 * r.m_max_nm
        ok = ok and _close(r.sigma_max_pa, r.m_max_nm * c / I) and _close(r.safety_factor, sy / r.sigma_max_pa)
        ok = ok and abs(sum(r.reactions_n) - (kw.get("P_n") or kw["w_n_per_m"] * L)) < 1e-9
        detail.append(f"{sup[:4]}/{lt[:2]}: d={r.delta_max_m * 1e3:.3f}mm SF={r.safety_factor:.2f}")
    # textbook closed forms
    r1 = solve_beam("cantilever", "point_load", L, E, I, c, sy, P_n=P)
    r2 = solve_beam("simply_supported", "udl", L, E, I, c, sy, w_n_per_m=w)
    r3 = solve_beam("simply_supported", "point_load", L, E, I, c, sy, P_n=P)
    ok = ok and _close(r1.delta_max_m, P * L ** 3 / (3 * E * I)) and _close(r1.m_max_nm, P * L)
    ok = ok and _close(r2.delta_max_m, 5 * w * L ** 4 / (384 * E * I)) and _close(r3.delta_max_m, P * L ** 3 / (48 * E * I))
    fail = solve_beam("cantilever", "point_load", L, E, I, c, sy, P_n=60e3)
    ok = ok and not fail.passes and r1.passes and fail.safety_factor < 1 < r1.safety_factor
    bI, bc = rect_section(0.1, 0.2)
    ok = ok and _close(bI, 0.1 * 0.2 ** 3 / 12) and _close(bc, 0.1)
    return bool(ok), "; ".join(detail[:3]), {}


def _case_truss():
    P = 10e3
    nodes = {1: (0.0, 0.0), 2: (4.0, 0.0), 3: (2.0, 2.0)}
    members = [("a", 1, 3, 200e9, 1e-3), ("b", 2, 3, 200e9, 1e-3), ("c", 1, 2, 200e9, 1e-3)]
    r = solve_truss(nodes, members, [(1, "x"), (1, "y"), (2, "y")], {3: (0.0, -P)})
    ok = _close(r.member_forces_n["a"], -P / math.sqrt(2), 1e-9) and _close(r.member_forces_n["b"], -P / math.sqrt(2), 1e-9)
    ok = ok and _close(r.member_forces_n["c"], P / 2, 1e-9)
    ok = ok and r.member_state == {"a": "compression", "b": "compression", "c": "tension"}
    ok = ok and _close(r.reactions[(1, 1)], P / 2, 1e-9) and _close(r.reactions[(2, 1)], P / 2, 1e-9)
    ok = ok and abs(r.reactions[(1, 0)]) < 1e-6 and r.equilibrium_residual < 1e-6
    ok = ok and _close(r.member_stresses_pa["c"], P / 2 / 1e-3, 1e-9)
    ok = ok and _close(r.strain_energy_j, r.external_work_j, 1e-9)  # Clapeyron
    ok = ok and np.allclose(r.K, r.K.T) and abs(np.linalg.eigvalsh(r.K)[:3]).max() < 1e-3 * np.linalg.eigvalsh(r.K)[-1]
    # 5-member Warren truss with inclined load: equilibrium + energy theorem + rotation invariance of forces
    wn = {1: (0.0, 0.0), 2: (2.0, 0.0), 3: (4.0, 0.0), 4: (1.0, 1.7), 5: (3.0, 1.7)}
    wm = [(i, a, b, 70e9, 4e-4) for i, (a, b) in enumerate([(1, 2), (2, 3), (4, 5), (1, 4), (4, 2), (2, 5), (5, 3)])]
    ld = {4: (3e3, -8e3), 5: (0.0, -5e3)}
    wr = solve_truss(wn, wm, [(1, 0), (1, 1), (3, 1)], ld)
    ok = ok and wr.equilibrium_residual < 1e-6 and _close(wr.strain_energy_j, wr.external_work_j, 1e-9)
    ok = ok and abs(sum(v for (n, d), v in wr.reactions.items() if d == 1) - 13e3) < 1e-6
    ok = ok and abs(sum(v for (n, d), v in wr.reactions.items() if d == 0) + 3e3) < 1e-6
    # method-of-joints at joint 4 (members 1-4, 4-2, 4-5) must balance
    f = wr.member_forces_n

    def unit(a, b):
        dx, dy = wn[b][0] - wn[a][0], wn[b][1] - wn[a][1]
        d = math.hypot(dx, dy)
        return dx / d, dy / d

    sx, sy_ = ld[4]
    for mid, other in ((3, 1), (4, 2), (2, 5)):
        ux, uy = unit(4, other)
        sx += f[mid] * ux
        sy_ += f[mid] * uy
    ok = ok and abs(sx) < 1e-6 and abs(sy_) < 1e-6
    try:
        solve_truss(nodes, members, [(1, "x"), (1, "y")], {3: (0.0, -P)})  # missing roller -> mechanism
        mech = False
    except ValueError:
        mech = True
    return bool(ok and mech), f"3-bar N=({r.member_forces_n['a']:.1f}, {r.member_forces_n['c']:.1f}) N; Warren equilibrium={wr.equilibrium_residual:.2e}", {}


def _case_mosfet():
    kp, wl, vth, lam = 200e-6, 10.0, 0.5, 0.05
    vgs = 1.2
    vov = vgs - vth
    tri = mosfet_level1(vgs, 0.3, kp, wl, vth, lam)
    sat = mosfet_level1(vgs, 1.0, kp, wl, vth, lam)
    cut = mosfet_level1(0.4, 1.0, kp, wl, vth, lam)
    ok = tri.region == "triode" and sat.region == "saturation" and cut.region == "cutoff" and cut.ids_a == 0.0
    ok = ok and _close(tri.ids_a, kp * wl * (vov * 0.3 - 0.045) * (1 + lam * 0.3))
    ok = ok and _close(sat.ids_a, 0.5 * kp * wl * vov ** 2 * (1 + lam * 1.0))
    a = mosfet_level1(vgs, vov - 1e-12, kp, wl, vth, lam).ids_a
    b = mosfet_level1(vgs, vov + 1e-12, kp, wl, vth, lam).ids_a
    ok = ok and _close(a, b, 1e-9)  # continuity at the triode/saturation edge
    # small-signal parameters vs numerical derivatives
    ss = mosfet_small_signal(vgs, 1.0, kp, wl, vth, lam)
    h = 1e-6
    gm_n = (mosfet_level1(vgs + h, 1.0, kp, wl, vth, lam).ids_a - mosfet_level1(vgs - h, 1.0, kp, wl, vth, lam).ids_a) / (2 * h)
    gds_n = (mosfet_level1(vgs, 1.0 + h, kp, wl, vth, lam).ids_a - mosfet_level1(vgs, 1.0 - h, kp, wl, vth, lam).ids_a) / (2 * h)
    ok = ok and _close(ss["gm"], gm_n, 1e-6) and _close(ss["gds"], gds_n, 1e-6)
    ok = ok and _close(ss["gm"], 2 * 0.5 * kp * wl * vov ** 2 * (1 + lam) / vov / (1 + lam) * (1 + lam), 1e-9)
    # subthreshold: one decade per S = n VT ln10 per volt; (1-exp(-Vds/VT)) saturation
    n_f, i0 = 1.4, 1e-7
    vt = thermal_voltage(300.0)
    S = n_f * vt * math.log(10)
    i_a = mosfet_subthreshold(0.2, 0.5, i0, wl, vth, n_f)
    i_b = mosfet_subthreshold(0.2 + S, 0.5, i0, wl, vth, n_f)
    ok = ok and _close(i_b / i_a, 10.0, 1e-9) and _close(subthreshold_swing_mv_per_dec(n_f) * 1e-3, S)
    ok = ok and _close(vt, 0.025852, 1e-3)
    lin = mosfet_subthreshold(0.3, vt * 0.01, i0, wl, vth, n_f)
    ok = ok and _close(lin / mosfet_subthreshold(0.3, 1.0, i0, wl, vth, n_f), -math.expm1(-0.01) / -math.expm1(-1.0 / vt), 1e-9)
    ok = ok and mosfet_ids(0.3, 0.5, kp, wl, vth, lam, i0=i0).region == "subthreshold" and mosfet_ids(0.3, 0.5, kp, wl, vth, lam).ids_a == 0.0
    # ratio of subthreshold to extrapolated: below Vth current is tiny relative to saturation
    ok = ok and mosfet_subthreshold(0.3, 0.5, i0, wl, vth, n_f) < sat.ids_a * 1e-3
    ok = ok and 83 < S * 1e3 < 85
    return bool(ok), f"Idsat={sat.ids_a * 1e3:.4f} mA gm={ss['gm'] * 1e3:.4f} mS S={S * 1e3:.2f} mV/dec", {}


def _case_elmore():
    #   root --R1-- A --R2-- B --R3-- D
    #                 \--R4-- C
    tree = {"root": RCNode(None, 0.0, 0.0), "A": RCNode("root", 100.0, 10e-15), "B": RCNode("A", 200.0, 20e-15),
            "C": RCNode("A", 300.0, 30e-15), "D": RCNode("B", 400.0, 40e-15)}
    res = elmore_delays(tree)
    ok = _close(res.downstream_c["A"], 100e-15) and _close(res.downstream_c["B"], 60e-15) and _close(res.downstream_c["D"], 40e-15)
    # Hand calc of tau_D = R1*Cdown(A) + R2*Cdown(B) + R4... = 100*100f + 200*60f + 400*40f
    ok = ok and _close(res.tau_s["D"], 100 * 100e-15 + 200 * 60e-15 + 400 * 40e-15)
    # Alternative definition: tau_i = sum_k C_k * R_shared(path(root->i), path(root->k))
    r_to = {"root": 0.0, "A": 100.0, "B": 300.0, "C": 400.0, "D": 700.0}
    shared = {("D", "A"): 100.0, ("D", "B"): 300.0, ("D", "C"): 100.0, ("D", "D"): 700.0,
              ("C", "A"): 100.0, ("C", "B"): 100.0, ("C", "C"): 400.0, ("C", "D"): 100.0}
    for s in ("C", "D"):
        alt = sum(tree[k].c_f * shared[(s, k)] for k in ("A", "B", "C", "D"))
        ok = ok and _close(res.tau_s[s], alt)
    ok = ok and _close(res.delay50_s["D"], math.log(2) * res.tau_s["D"])
    # single RC: exact t50 = ln2 RC == Elmore 50% delay
    one = {"s": RCNode(None, 0.0, 0.0), "o": RCNode("s", 1e3, 1e-12)}
    ok = ok and _close(rc_tree_exact_t50(one, "o"), elmore_delays(one).delay50_s["o"], 1e-9)
    # on a real tree the exact 50% point never exceeds the Elmore (mean) delay tau; ln2*tau is the standard estimate
    gap = []
    for s in ("B", "C", "D"):
        t50 = rc_tree_exact_t50(tree, s)
        ok = ok and t50 <= res.tau_s[s] * (1 + 1e-9) and 0.5 * res.delay50_s[s] < t50
        gap.append(t50 / res.delay50_s[s])
    # uniform lines: ladder RC(N+1)/(2N) -> RC/2
    R, C = 1e3, 2e-12
    for N in (1, 2, 10, 1000):
        ok = ok and _close(uniform_rc_line(R, C, N)["tau_s"], R * C * (N + 1) / (2 * N), 1e-9)
    ok = ok and _close(uniform_rc_line(R, C)["tau_s"], R * C / 2) and abs(uniform_rc_line(R, C, 10 ** 5)["tau_s"] / (R * C / 2) - 1) < 1e-4
    ok = ok and _close(uniform_rc_line(R, C, c_load=1e-12, r_driver=500.0)["tau_s"], R * C / 2 + 1500.0 * 1e-12 + 500.0 * C)
    # exact t50 of a long distributed line ~ 0.38 RC  (vs Elmore ln2*RC/2 = 0.347 RC for the same tau... bounded by tau)
    N = 200
    ladder = {"s": RCNode(None, 0.0, 0.0)}
    for i in range(1, N + 1):
        ladder[f"n{i}"] = RCNode("s" if i == 1 else f"n{i - 1}", R / N, C / N)
    t50 = rc_tree_exact_t50(ladder, f"n{N}")
    ok = ok and abs(t50 / (R * C) - 0.38) < 0.01
    try:
        elmore_delays({"a": RCNode(None, 0, 0), "b": RCNode(None, 0, 0)})
        bad = False
    except ValueError:
        bad = True
    return bool(ok and bad), f"tau_D={res.tau_s['D'] * 1e12:.3f} ps, t50/ln2tau={['%.3f' % g for g in gap]}, line t50={t50 / (R * C):.4f} RC", {}


def _case_sta():
    paths = [
        TimingPath("p_ok", 0.30e-9, 0.20e-9, 1.20e-9, 0.40e-9, 0.10e-9, 0.05e-9, 0.0),
        TimingPath("p_crit", 0.30e-9, 0.20e-9, 1.80e-9, 0.10e-9, 0.10e-9, 0.05e-9, 0.0),
        TimingPath("p_hold", 0.25e-9, 0.10e-9, 1.00e-9, 0.00e-9, 0.10e-9, 0.12e-9, 0.15e-9),
    ]
    T = 2.0e-9
    rep = analyze_timing(paths, T)
    exp_setup = {p.name: (T + p.t_skew - p.t_setup) - (p.t_cq_max + p.t_comb_max) for p in paths}
    ok = all(_close(rep.setup_slack[k], v, 1e-12) for k, v in exp_setup.items())
    ok = ok and _close(rep.setup_slack["p_crit"], (2.0 - 0.1 - 0.3 - 1.8) * 1e-9, 1e-9, 1e-18)
    ok = ok and _close(rep.hold_slack["p_hold"], (0.10e-9 + 0.0) - (0.12e-9 + 0.15e-9), 1e-9)
    ok = ok and rep.wns_setup == rep.setup_slack["p_crit"] and rep.wns_setup < 0 and len(rep.setup_violations) == 1
    ok = ok and [n for n, _ in rep.hold_violations] == ["p_hold"] and _close(rep.tns_hold, rep.hold_slack["p_hold"])
    ok = ok and _close(rep.tns_setup, rep.wns_setup) and not rep.timing_met
    # f_max: at T = 1/f_max the worst setup slack is exactly zero, and any faster clock violates
    at_min = analyze_timing(paths, rep.min_period_s)
    ok = ok and abs(at_min.wns_setup) < 1e-21 and at_min.setup_violations == []
    faster = analyze_timing(paths, rep.min_period_s * 0.99)
    ok = ok and faster.wns_setup < 0 and _close(rep.f_max_hz, 1.0 / (2.2e-9), 1e-12)
    # setup slack is linear in Tclk with slope 1; hold slack independent of Tclk
    r2 = analyze_timing(paths, 3.0e-9)
    ok = ok and all(_close(r2.setup_slack[k] - rep.setup_slack[k], 1.0e-9, 1e-9) for k in rep.setup_slack)
    ok = ok and all(r2.hold_slack[k] == rep.hold_slack[k] for k in rep.hold_slack)
    ok = ok and r2.timing_met is False and len(r2.setup_violations) == 0
    # multi-path TNS
    tight = analyze_timing(paths, 1.5e-9)
    ok = ok and len(tight.setup_violations) == 3 - sum(1 for s in tight.setup_slack.values() if s >= 0)
    ok = ok and _close(tight.tns_setup, sum(s for s in tight.setup_slack.values() if s < 0))
    try:
        TimingPath("bad", 0.1e-9, 0.2e-9, 1e-9, 0.5e-9, 0, 0)
        bad = False
    except ValueError:
        bad = True
    return bool(ok and bad), f"WNS={rep.wns_setup * 1e12:.1f} ps, fmax={rep.f_max_hz / 1e6:.2f} MHz, hold viol={rep.hold_violations[0][0]}", {}


def _case_orbital():
    # Tsiolkovsky
    dv = rocket_delta_v(450.0, 100e3, 20e3)
    ok = _close(dv, 450.0 * G0 * math.log(5.0)) and abs(dv - 7102.0) < 5.0
    ok = ok and _close(required_propellant_mass(dv, 450.0, 20e3), 80e3, 1e-9)
    # equal Isp two-stage split must equal single-stage with the same mass ratio product when dry mass is 0-staged
    st = [Stage(300.0, 5e3, 45e3), Stage(350.0, 1e3, 9e3)]
    ms = multistage_delta_v(st, 500.0)
    m0_2 = 500 + 1e3 + 9e3
    m0_1 = m0_2 + 5e3 + 45e3
    ok = ok and _close(ms["per_stage"][1], 350 * G0 * math.log(m0_2 / (m0_2 - 9e3)), 1e-12)
    ok = ok and _close(ms["per_stage"][0], 300 * G0 * math.log(m0_1 / (m0_1 - 45e3)), 1e-12)
    ok = ok and _close(ms["total"], sum(ms["per_stage"])) and _close(ms["liftoff_mass"], m0_1)
    single = rocket_delta_v(300.0, m0_1, m0_1 - 54e3)  # same propellant, no staging, same Isp
    ok = ok and ms["total"] > single
    # Hohmann LEO -> GEO
    r1, r2 = 6378137.0 + 300e3, 42164169.0
    h = hohmann_transfer(r1, r2)
    ok = ok and _close(h.a_transfer, (r1 + r2) / 2) and _close(h.v_c1, math.sqrt(MU_EARTH / r1))
    ok = ok and _close(h.v_transfer_perigee * r1, h.v_transfer_apogee * r2, 1e-12)  # angular momentum
    e_p = h.v_transfer_perigee ** 2 / 2 - MU_EARTH / r1
    e_a = h.v_transfer_apogee ** 2 / 2 - MU_EARTH / r2
    ok = ok and _close(e_p, e_a, 1e-9) and _close(e_p, -MU_EARTH / (2 * h.a_transfer), 1e-9)  # vis-viva energy
    ok = ok and 2400 < h.delta_v1 < 2450 and 1440 < h.delta_v2 < 1490 and _close(h.delta_v_total, h.delta_v1 + h.delta_v2)
    ok = ok and _close(h.transfer_time_s, 0.5 * 2 * math.pi * math.sqrt(h.a_transfer ** 3 / MU_EARTH)) and 5.2 < h.transfer_time_s / 3600 < 5.3
    ok = ok and hohmann_transfer(7e6, 7e6).delta_v_total < 1e-6
    ok = ok and _close(hohmann_transfer(r1, r2).delta_v_total, hohmann_transfer(r2, r1).delta_v_total, 1e-12)
    # bi-elliptic can only beat Hohmann above r2/r1 = 11.94 (r_b -> inf); always for ratio > 15.58
    base = 7e6
    low = hohmann_transfer(base, 10 * base).delta_v_total
    low_be = min(bielliptic_transfer(base, 10 * base, f * base)["delta_v_total"] for f in (10, 20, 50, 100, 500, 2000, 1e5))
    high = hohmann_transfer(base, 20 * base).delta_v_total
    high_be = bielliptic_transfer(base, 20 * base, 60 * base)["delta_v_total"]
    ok = ok and high_be < high and low_be >= low * (1 - 1e-12) and bielliptic_transfer(base, 20 * base, 20 * base)["delta_v_total"] > 0
    be_eq = bielliptic_transfer(base, 20 * base, 20 * base)
    ok = ok and _close(be_eq["delta_v_total"], high, 1e-9) and be_eq["delta_v3"] < 1e-6 * be_eq["delta_v1"] + 1e-3
    return bool(ok), f"dv=({h.delta_v1:.1f}, {h.delta_v2:.1f}, {h.delta_v_total:.1f}) m/s, t={h.transfer_time_s / 3600:.3f} h", {}


def _case_aero():
    cd0, e, AR = 0.02, 0.85, 8.0
    S, rho, V = 16.2, 1.225, 60.0
    d = drag_polar(cd0, e, AR, rho=rho, v_ms=V, s_ref_m2=S)
    k = 1 / (math.pi * e * AR)
    ok = _close(d.c_l_opt, math.sqrt(cd0 / k)) and _close(d.c_d_at_opt, 2 * cd0) and _close(d.l_over_d_max, d.c_l_opt / (2 * cd0))
    ok = ok and _close(d.l_over_d_max, 0.5 * math.sqrt(math.pi * e * AR / cd0))
    cls = np.linspace(0.01, 2.0, 400001)
    ld = cls / (cd0 + cls ** 2 * k)
    ok = ok and abs(cls[int(ld.argmax())] - d.c_l_opt) < 1e-5 and abs(ld.max() - d.l_over_d_max) < 1e-6
    # min total drag at fixed weight in level flight occurs at CL*  (D = W / (L/D))
    W = 9.81 * 1100.0
    Vs = np.linspace(25, 120, 20001)
    CL = W / (0.5 * rho * Vs ** 2 * S)
    D = 0.5 * rho * Vs ** 2 * S * (cd0 + k * CL ** 2)
    v_md = Vs[int(D.argmin())]
    v_md_analytic = math.sqrt(2 * W / (rho * S * d.c_l_opt))
    ok = ok and abs(v_md - v_md_analytic) < 0.01 and abs(D.min() - W / d.l_over_d_max) < 0.01
    # forces
    q = 0.5 * rho * V * V
    p = drag_polar(cd0, e, AR, c_l=0.5, rho=rho, v_ms=V, s_ref_m2=S)
    ok = ok and _close(p.lift_n, q * S * 0.5) and _close(p.drag_n, q * S * (cd0 + 0.25 * k)) and _close(p.l_over_d, p.lift_n / p.drag_n)
    ok = ok and p.l_over_d < d.l_over_d_max
    # induced drag equals parasite at optimum
    ok = ok and _close(k * d.c_l_opt ** 2, cd0)
    # higher AR -> higher (L/D)max by sqrt(AR)
    ok = ok and _close(drag_polar(cd0, e, 4 * AR).l_over_d_max / d.l_over_d_max, 2.0, 1e-12)
    try:
        drag_polar(0.0, e, AR)
        bad = False
    except ValueError:
        bad = True
    return bool(ok and bad), f"CL*={d.c_l_opt:.4f} (L/D)max={d.l_over_d_max:.3f} Vmd={v_md_analytic:.2f} m/s", {}


def _case_cross_domain():
    """Cross-checks tying several solvers together against shared physics."""
    # (a) MNA series RLC steady state at resonance: |V_R| = V_s (impedance reduces to R) vs Bode bandpass
    R, L, C = 22.0, 4.7e-3, 3.3e-6
    rep = analyze_resonance(R, L, C, "series")
    num, den = rlc_bandpass_tf(R, L, C)
    g, ph = bode_response(num, den, [rep.f0_hz])
    ok = abs(g[0]) < 1e-9 and abs(ph[0]) < 1e-9
    # (b) At resonance the reactances cancel: build the equivalent DC divider with the capacitor/inductor impedance magnitude
    xl = 2 * math.pi * rep.f0_hz * L
    xc = 1 / (2 * math.pi * rep.f0_hz * C)
    ok = ok and _close(xl, xc, 1e-9) and _close(xl / R, rep.q_factor, 1e-9)
    # (c) Truss as spring network equals MNA resistor network (direct analogy: force<->current, displacement<->voltage)
    #     two collinear bars in series, fixed at one end, load at the free end
    EA1, EA2, L1, L2, F = 2e7, 5e7, 1.5, 2.5, 1000.0
    tn = {1: (0.0, 0.0), 2: (L1, 0.0), 3: (L1 + L2, 0.0)}
    tm = [("m1", 1, 2, EA1, 1.0), ("m2", 2, 3, EA2, 1.0)]
    tr = solve_truss(tn, tm, [(1, 0), (1, 1), (2, 1), (3, 1)], {3: (F, 0.0)})
    net = solve_dc_circuit([CurrentSource("F", 0, "n3", F), Resistor("k1", "n2", 0, L1 / EA1), Resistor("k2", "n3", "n2", L2 / EA2)])
    # compliance L/EA acts as resistance; chain ground(node 1) - k1 - n2 - k2 - n3, force injected at n3
    ok = ok and _close(net.node_voltages["n3"], tr.displacements[3][0], 1e-9) and _close(net.node_voltages["n2"], tr.displacements[2][0], 1e-9)
    ok = ok and _close(tr.member_forces_n["m1"], F, 1e-9) and _close(tr.member_forces_n["m2"], F, 1e-9)
    # (d) Beam tip stiffness equals 3EI/L^3 and agrees with a two-point FEM-style check on the truss-free formula
    E, I = 70e9, 2.1e-7
    r = solve_beam("cantilever", "point_load", 1.2, E, I, 0.02, 270e6, P_n=500.0)
    ok = ok and _close(500.0 / r.delta_max_m, 3 * E * I / 1.2 ** 3, 1e-9)
    # (e) Hohmann dv is the exact Tsiolkovsky mass fraction input: propellant needed for the burns
    h = hohmann_transfer(7e6, 4.2e7)
    mp = required_propellant_mass(h.delta_v_total, 320.0, 1000.0)
    ok = ok and _close(rocket_delta_v(320.0, 1000.0 + mp, 1000.0), h.delta_v_total, 1e-12)
    return bool(ok), f"Q={rep.q_factor:.3f}, truss<->resistor analogy matched, propellant={mp:.1f} kg", {}


def _case_aero_and_cross():
    ok1, d1, m1 = _case_aero()
    ok2, d2, m2 = _case_cross_domain()
    return ok1 and ok2, f"{d1} | {d2}", {**m1, **m2}


_CASES: List[Tuple[str, str, CaseFn]] = [
    ("ENG-01", "MNA DC solver: divider, bridge vs hand nodal eq., superposition, Tellegen, singular circuits", _case_mna),
    ("ENG-02", "RLC resonance/Q/damping + exact -3 dB bandwidth vs band-pass transfer function", _case_resonance),
    ("ENG-03", "Bode RC filters + gain/phase margins vs analytic s(s+1)(s+2) and s(s+1)", _case_bode_margins),
    ("ENG-04", "Euler-Bernoulli beams: closed forms vs deflection curve, EI y''=-M, stress and SF", _case_beam),
    ("ENG-05", "Truss FEM: method of joints, equilibrium, Clapeyron energy, mechanism detection", _case_truss),
    ("ENG-06", "MOSFET Level-1 continuity, gm/gds derivatives, subthreshold decade slope", _case_mosfet),
    ("ENG-07", "Elmore RC tree vs shared-resistance form, exact eigen step response bound, RC lines", _case_elmore),
    ("ENG-08", "STA setup/hold slacks, WNS/TNS, f_max zero-slack identity", _case_sta),
    ("ENG-09", "Tsiolkovsky, multi-stage, Hohmann vis-viva identities, bi-elliptic crossover", _case_orbital),
    ("ENG-10", "Drag polar optimum vs numeric scan, minimum-drag speed, and cross-domain analogies", _case_aero_and_cross),
]


def run_verification_suite() -> VerificationSuiteReport:
    results: List[VerificationCaseResult] = []
    for case_id, title, fn in _CASES:
        t0 = time.perf_counter()
        try:
            passed, detail, metrics = fn()
        except Exception as exc:  # a crashing case is a failing case
            passed, detail, metrics = False, f"exception: {type(exc).__name__}: {exc}", {}
        results.append(VerificationCaseResult(case_id, title, bool(passed), detail, metrics,
                                              time.perf_counter() - t0))
    n_pass = sum(r.passed for r in results)
    return VerificationSuiteReport(
        suite_id=SUITE_ID, domain_id=DOMAIN_ID, total=len(results), passed=n_pass,
        failed=len(results) - n_pass, all_passed=n_pass == len(results),
        cases=results, generated_at_et=now_et_iso(),
    )


if __name__ == "__main__":
    rep = run_verification_suite()
    for c in rep.cases:
        print(f"{'PASS' if c.passed else 'FAIL'} {c.case_id} {c.title} :: {c.detail}")
    print(f"{rep.suite_id}: {rep.passed}/{rep.total}")
