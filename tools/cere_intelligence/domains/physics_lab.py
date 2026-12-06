"""Physics lab: SI dimensional analysis, symplectic integration, 1D quantum spectra, thermo / EM.

Research and simulation only.  Pure Python ``math`` / ``fractions`` + NumPy; no scipy, no
network, no live execution.  Timestamps are US Eastern Time.  Heavy storage lives on the
UGREEN NAS.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Sequence

import numpy as np

try:  # real SDK (package import); falls back to minimal stubs when imported standalone
    from .domain_sdk import (
        DomainManifest,
        DomainPermissions,
        DomainRegistry,
        ValidationGateError,
        compute_digest,
        et_now_iso,
    )

    _SDK_AVAILABLE = True
except Exception:  # pragma: no cover - exercised by the standalone-import test
    import hashlib as _hashlib
    import json as _json
    from datetime import datetime as _datetime
    from zoneinfo import ZoneInfo as _ZoneInfo

    _SDK_AVAILABLE = False
    _FALLBACK_BLOCKED: tuple[str, ...] = (":18307", "127.0.0.1:18307", "localhost:18307", "cere-t4.service")

    class ValidationGateError(ValueError):  # type: ignore[no-redef]
        """A verification / evidence gate failed (fail-closed)."""

    def et_now_iso() -> str:  # type: ignore[no-redef]
        return _datetime.now(_ZoneInfo("America/New_York")).replace(microsecond=0).isoformat()

    def compute_digest(payload: Any) -> str:  # type: ignore[no-redef]
        text = _json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=True)
        return "sha256:" + _hashlib.sha256(text.encode("utf-8")).hexdigest()

    @dataclass(frozen=True)
    class DomainPermissions:  # type: ignore[no-redef]
        live_execution: bool = False
        external_network: bool = False
        prod_endpoint_access: bool = False
        allowed_environments: tuple[str, ...] = ("simulation", "research")
        blocked_endpoints: tuple[str, ...] = _FALLBACK_BLOCKED

    @dataclass
    class DomainManifest:  # type: ignore[no-redef]
        domain_id: str
        parent: str | None = None
        version: str = "0.1.0"
        ontology: dict[str, Any] = field(default_factory=lambda: {"concepts": [], "relations": []})
        shared_capabilities: list[str] = field(default_factory=list)
        specialist_capabilities: list[str] = field(default_factory=list)
        data_sources: list[dict[str, Any]] = field(default_factory=list)
        math_engines: list[str] = field(default_factory=list)
        simulators: list[str] = field(default_factory=list)
        verification_gates: list[str] = field(default_factory=list)
        permissions: DomainPermissions = field(default_factory=DomainPermissions)
        portability: dict[str, Any] = field(default_factory=lambda: {"cross_model": True})
        contribution_policy: dict[str, Any] = field(
            default_factory=lambda: {
                "allow_horizontal_publish": True,
                "require_independent_verification": True,
                "min_evidence_score": 0.85,
            }
        )
        storage_root: str = ""
        benchmarks: list[str] = field(default_factory=list)
        safety_boundaries: dict[str, Any] = field(
            default_factory=lambda: {
                "research_only": True,
                "blocked_endpoints": list(_FALLBACK_BLOCKED),
                "audit_required": True,
            }
        )
        created_at_et: str = field(default_factory=et_now_iso)

        def validate(self) -> "DomainManifest":
            if not self.domain_id or not self.storage_root:
                raise ValidationGateError("fallback manifest needs domain_id and storage_root")
            for hard in (":18307", "cere-t4.service"):
                if hard not in self.permissions.blocked_endpoints:
                    raise ValidationGateError(f"permissions.blocked_endpoints must include {hard!r}")
            if self.created_at_et.endswith("Z"):
                raise ValidationGateError("created_at_et must be Eastern Time (no 'Z')")
            return self

    @dataclass
    class _FallbackAsset:
        capability_id: str
        source_domain: str
        title: str
        summary: str
        asset_type: str
        verification_gate: str
        evidence: dict[str, Any]
        evidence_digest: str
        published_at_et: str

    class DomainRegistry:  # type: ignore[no-redef]
        """Minimal stand-in used only when ``domain_sdk`` cannot be imported."""

        def __init__(self) -> None:
            self._domains: dict[str, DomainManifest] = {}
            self._assets: dict[str, _FallbackAsset] = {}

        def register(self, manifest: DomainManifest, *, replace: bool = False) -> DomainManifest:
            manifest.validate()
            if manifest.domain_id in self._domains and not replace:
                raise ValidationGateError(f"domain {manifest.domain_id!r} already registered")
            if manifest.parent is not None and manifest.parent not in self._domains:
                raise ValidationGateError(f"parent {manifest.parent!r} is not registered")
            self._domains[manifest.domain_id] = manifest
            return manifest

        def get(self, domain_id: str) -> DomainManifest:
            return self._domains[domain_id]

        def __contains__(self, domain_id: object) -> bool:
            return domain_id in self._domains

        def publish_to_horizontal_library(
            self,
            source_domain: str,
            capability_id: str,
            title: str,
            summary: str,
            evidence: Mapping[str, Any],
            verification_gate: str,
            asset_type: str = "capability",
        ) -> _FallbackAsset:
            if source_domain not in self._domains:
                raise ValidationGateError(f"source domain {source_domain!r} is not registered")
            if verification_gate not in self._domains[source_domain].verification_gates:
                raise ValidationGateError(f"verification_gate {verification_gate!r} is not declared")
            if evidence.get("verified") is not True:
                raise ValidationGateError("evidence is not verified")
            ev = dict(evidence)
            asset = _FallbackAsset(
                capability_id, source_domain, title, summary, asset_type, verification_gate,
                ev, compute_digest(ev), et_now_iso(),
            )
            self._assets[capability_id] = asset
            return asset

        def list_horizontal_assets(self) -> list[_FallbackAsset]:
            return list(self._assets.values())

PHYSICS_STORAGE_ROOT = "/mnt/nas/Models/cere-intelligence-library/domains/physics"
R_GAS = 8.31446261815324  # J / (mol K), CODATA 2018
K_E = 8.9875517923e9  # N m^2 / C^2

# --------------------------------------------------------------------------- manifest
PHYSICS_LAB_MANIFEST: DomainManifest = DomainManifest(
    domain_id="physics",
    parent=None,
    version="1.0.0",
    ontology={
        "concepts": ["field", "particle", "symmetry", "conservation_law", "hamiltonian", "dimension", "ensemble"],
        "relations": ["couples_to", "conserves", "decays_to", "evolves_under", "is_dimensionally_consistent_with"],
    },
    shared_capabilities=["numerical_verification", "evidence_tracking", "symbolic_reasoning"],
    specialist_capabilities=[
        "si_dimensional_analysis",
        "velocity_verlet_symplectic_integrator",
        "kepler_two_body",
        "fd_schrodinger_1d_spectrum",
        "ideal_gas_thermodynamics",
        "coulomb_lorentz_electromagnetism",
    ],
    data_sources=[{"name": "synthetic_deterministic_inputs", "kind": "synthetic", "network": False}],
    math_engines=["velocity_verlet", "tridiagonal_eigh", "si_dimension_vectors"],
    simulators=["classical_orbit_simulator", "fd_quantum_spectrum_solver"],
    verification_gates=[
        "physics_comp_10_suite",
        "symplectic_conservation_check",
        "dimensional_analysis_gate",
    ],
    permissions=DomainPermissions(live_execution=False),
    storage_root=PHYSICS_STORAGE_ROOT,
    benchmarks=["Physics-Comp-10"],
).validate()


# --------------------------------------------------------------------------- validation helpers
def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _positive(name: str, value: Any) -> float:
    v = _finite(name, value)
    if v <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return v


def _vec(name: str, value: Any, dim: int | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 1-D vector")
    if dim is not None and arr.size != dim:
        raise ValueError(f"{name} must have length {dim}, got {arr.size}")
    return arr


# --------------------------------------------------------------------------- dimensional analysis
class DimensionalAnalysisError(ValueError):
    """An equation or sum mixes incompatible SI dimensions (fail-closed)."""


_DIM_SYMBOLS = ("M", "L", "T", "I", "Theta", "N", "J")


@dataclass(frozen=True)
class SIDimension:
    """Exponent 7-vector over ``[M, L, T, I, Theta, N, J]`` (kg, m, s, A, K, mol, cd)."""

    exponents: tuple[Fraction, ...] = (Fraction(0),) * 7

    def __post_init__(self) -> None:
        exps = tuple(self.exponents)
        if len(exps) != 7:
            raise DimensionalAnalysisError(f"SIDimension needs 7 exponents [M,L,T,I,Theta,N,J], got {len(exps)}")
        coerced: list[Fraction] = []
        for e in exps:
            if isinstance(e, bool) or not isinstance(e, (int, Fraction)):
                raise DimensionalAnalysisError(f"exponent must be int or Fraction, got {e!r}")
            coerced.append(Fraction(e))
        object.__setattr__(self, "exponents", tuple(coerced))

    def __mul__(self, other: SIDimension) -> SIDimension:
        if not isinstance(other, SIDimension):
            return NotImplemented
        return SIDimension(tuple(a + b for a, b in zip(self.exponents, other.exponents)))

    def __truediv__(self, other: SIDimension) -> SIDimension:
        if not isinstance(other, SIDimension):
            return NotImplemented
        return SIDimension(tuple(a - b for a, b in zip(self.exponents, other.exponents)))

    def __pow__(self, power: int | Fraction) -> SIDimension:
        if isinstance(power, bool) or not isinstance(power, (int, Fraction)):
            raise DimensionalAnalysisError(f"dimension power must be int or Fraction, got {power!r}")
        return SIDimension(tuple(a * power for a in self.exponents))

    def is_dimensionless(self) -> bool:
        return all(e == 0 for e in self.exponents)

    def __str__(self) -> str:
        parts = [f"{s}^{e}" if e != 1 else s for s, e in zip(_DIM_SYMBOLS, self.exponents) if e != 0]
        return " ".join(parts) if parts else "1"


def _dim(*e: int) -> SIDimension:
    return SIDimension(tuple(Fraction(x) for x in e))


DIM_DIMENSIONLESS = _dim(0, 0, 0, 0, 0, 0, 0)
DIM_MASS = _dim(1, 0, 0, 0, 0, 0, 0)
DIM_LENGTH = _dim(0, 1, 0, 0, 0, 0, 0)
DIM_TIME = _dim(0, 0, 1, 0, 0, 0, 0)
DIM_CURRENT = _dim(0, 0, 0, 1, 0, 0, 0)
DIM_TEMPERATURE = _dim(0, 0, 0, 0, 1, 0, 0)
DIM_AMOUNT = _dim(0, 0, 0, 0, 0, 1, 0)
DIM_LUMINOUS = _dim(0, 0, 0, 0, 0, 0, 1)
DIM_VELOCITY = DIM_LENGTH / DIM_TIME
DIM_ACCELERATION = DIM_VELOCITY / DIM_TIME
DIM_MOMENTUM = DIM_MASS * DIM_VELOCITY
DIM_FORCE = DIM_MASS * DIM_ACCELERATION
DIM_ENERGY = DIM_FORCE * DIM_LENGTH
DIM_POWER = DIM_ENERGY / DIM_TIME
DIM_PRESSURE = DIM_FORCE / (DIM_LENGTH**2)
DIM_CHARGE = DIM_CURRENT * DIM_TIME
DIM_ELECTRIC_FIELD = DIM_FORCE / DIM_CHARGE
DIM_MAGNETIC_FIELD = DIM_FORCE / (DIM_CHARGE * DIM_VELOCITY)
DIM_ENTROPY = DIM_ENERGY / DIM_TEMPERATURE
DIM_ANGULAR_MOMENTUM = DIM_LENGTH * DIM_MOMENTUM


@dataclass(frozen=True)
class PhysicalQuantity:
    value: float
    dim: SIDimension
    name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.dim, SIDimension):
            raise DimensionalAnalysisError("dim must be an SIDimension")
        object.__setattr__(self, "value", _finite("value", self.value))

    def _check_same(self, other: PhysicalQuantity, op: str) -> None:
        if not isinstance(other, PhysicalQuantity):
            raise DimensionalAnalysisError(f"cannot {op} a PhysicalQuantity and {type(other).__name__}")
        if self.dim != other.dim:
            raise DimensionalAnalysisError(f"cannot {op} [{self.dim}] and [{other.dim}]")

    def __add__(self, other: PhysicalQuantity) -> PhysicalQuantity:
        self._check_same(other, "add")
        return PhysicalQuantity(self.value + other.value, self.dim, self.name)

    def __sub__(self, other: PhysicalQuantity) -> PhysicalQuantity:
        self._check_same(other, "subtract")
        return PhysicalQuantity(self.value - other.value, self.dim, self.name)

    def __mul__(self, other: PhysicalQuantity | float | int) -> PhysicalQuantity:
        if isinstance(other, PhysicalQuantity):
            return PhysicalQuantity(self.value * other.value, self.dim * other.dim)
        return PhysicalQuantity(self.value * _finite("scalar", other), self.dim, self.name)

    __rmul__ = __mul__

    def __truediv__(self, other: PhysicalQuantity | float | int) -> PhysicalQuantity:
        if isinstance(other, PhysicalQuantity):
            if other.value == 0.0:
                raise ZeroDivisionError("division by a zero-valued quantity")
            return PhysicalQuantity(self.value / other.value, self.dim / other.dim)
        s = _finite("scalar", other)
        if s == 0.0:
            raise ZeroDivisionError("division by zero")
        return PhysicalQuantity(self.value / s, self.dim, self.name)

    def __pow__(self, power: int | Fraction) -> PhysicalQuantity:
        d = self.dim**power
        return PhysicalQuantity(self.value ** float(power), d)


def assert_dimensionally_consistent(
    lhs: SIDimension | PhysicalQuantity, rhs: SIDimension | PhysicalQuantity, context: str = ""
) -> None:
    """Raise :class:`DimensionalAnalysisError` unless both sides have identical SI dimensions."""
    ld = lhs.dim if isinstance(lhs, PhysicalQuantity) else lhs
    rd = rhs.dim if isinstance(rhs, PhysicalQuantity) else rhs
    if not isinstance(ld, SIDimension) or not isinstance(rd, SIDimension):
        raise DimensionalAnalysisError("operands must be SIDimension or PhysicalQuantity")
    if ld != rd:
        where = f" in {context}" if context else ""
        raise DimensionalAnalysisError(f"dimensional mismatch{where}: [{ld}] != [{rd}]")


# --------------------------------------------------------------------------- velocity Verlet
@dataclass(frozen=True)
class VerletTrajectoryResult:
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    kinetic: np.ndarray
    potential: np.ndarray
    total_energy: np.ndarray
    angular_momentum: np.ndarray | None
    max_rel_energy_drift: float
    max_abs_energy_drift: float
    max_angular_momentum_drift: float | None
    dt: float
    steps: int


def _angular_momentum(r: np.ndarray, v: np.ndarray, mass: float) -> np.ndarray | float:
    if r.size == 2:
        return mass * (r[0] * v[1] - r[1] * v[0])
    return mass * np.cross(r, v)


def velocity_verlet_integrate(
    r0: Sequence[float],
    v0: Sequence[float],
    accel_fn: Callable[[np.ndarray], np.ndarray],
    potential_fn: Callable[[np.ndarray], float],
    dt: float,
    steps: int,
    mass: float = 1.0,
) -> VerletTrajectoryResult:
    """Symplectic velocity-Verlet in ``d`` dimensions with per-step energy / L diagnostics."""
    r = _vec("r0", r0)
    v = _vec("v0", v0, r.size)
    h = _positive("dt", dt)
    m = _positive("mass", mass)
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    steps = int(steps)
    d = r.size
    rs = np.empty((steps + 1, d))
    vs = np.empty((steps + 1, d))
    pot = np.empty(steps + 1)
    rs[0], vs[0] = r, v
    a = np.asarray(accel_fn(r), dtype=float)
    if a.shape != (d,) or not np.all(np.isfinite(a)):
        raise ValueError("accel_fn must return a finite vector with the same dimension as r0")
    pot[0] = float(potential_fn(r))
    for n in range(steps):
        r = r + v * h + 0.5 * a * h * h
        a_new = np.asarray(accel_fn(r), dtype=float)
        if not np.all(np.isfinite(a_new)):
            raise ValueError(f"non-finite acceleration at step {n + 1}")
        v = v + 0.5 * (a + a_new) * h
        a = a_new
        rs[n + 1], vs[n + 1] = r, v
        pot[n + 1] = float(potential_fn(r))
    kin = 0.5 * m * np.einsum("ij,ij->i", vs, vs)
    total = kin + pot
    e0 = total[0]
    abs_drift = np.abs(total - e0)
    scale = abs(e0) if e0 != 0.0 else max(float(np.max(np.abs(total))), 1.0)
    ang: np.ndarray | None = None
    ang_drift: float | None = None
    if d in (2, 3):
        ang = np.array([_angular_momentum(rs[i], vs[i], m) for i in range(steps + 1)], dtype=float)
        diff = np.abs(ang - ang[0])
        diff = diff if diff.ndim == 1 else np.linalg.norm(diff, axis=1)
        ang_drift = float(np.max(diff))
    return VerletTrajectoryResult(
        times=h * np.arange(steps + 1),
        positions=rs,
        velocities=vs,
        kinetic=kin,
        potential=pot,
        total_energy=total,
        angular_momentum=ang,
        max_rel_energy_drift=float(np.max(abs_drift) / scale),
        max_abs_energy_drift=float(np.max(abs_drift)),
        max_angular_momentum_drift=ang_drift,
        dt=h,
        steps=steps,
    )


@dataclass(frozen=True)
class KeplerOrbitResult:
    trajectory: VerletTrajectoryResult
    mu: float
    specific_energy: float
    semi_major_axis: float
    eccentricity_vector: np.ndarray
    eccentricity: float
    period: float
    kepler_third_law_ratio: float  # T^2 / a^3, analytically 4 pi^2 / mu
    max_rel_energy_drift: float
    max_angular_momentum_drift: float
    final_eccentricity_error: float


def simulate_kepler_orbit(
    r0: Sequence[float],
    v0: Sequence[float],
    mu: float = 1.0,
    dt: float = 1e-3,
    steps: int = 10000,
    mass: float = 1.0,
) -> KeplerOrbitResult:
    """Bound Kepler orbit with ``a(r) = -mu r / |r|^3`` and ``V(r) = -mu m / |r|``."""
    r = _vec("r0", r0)
    if r.size not in (2, 3):
        raise ValueError("Kepler orbit needs 2-D or 3-D vectors")
    v = _vec("v0", v0, r.size)
    mu_f = _positive("mu", mu)
    m = _positive("mass", mass)
    if float(np.linalg.norm(r)) == 0.0:
        raise ValueError("r0 must not be the singular origin")

    def accel(x: np.ndarray) -> np.ndarray:
        rad = float(np.linalg.norm(x))
        if rad == 0.0:
            raise ValueError("trajectory hit the Kepler singularity r = 0")
        return -mu_f * x / rad**3

    def pot(x: np.ndarray) -> float:
        return -mu_f * m / float(np.linalg.norm(x))

    eps = 0.5 * float(v @ v) - mu_f / float(np.linalg.norm(r))
    if eps >= 0.0:
        raise ValueError("orbit is unbound (specific energy >= 0); semi-major axis undefined")
    traj = velocity_verlet_integrate(r, v, accel, pot, dt, steps, m)
    a_semi = -mu_f / (2.0 * eps)
    r3 = np.append(r, 0.0) if r.size == 2 else r
    v3 = np.append(v, 0.0) if v.size == 2 else v
    h_vec = np.cross(r3, v3)
    e_vec = np.cross(v3, h_vec) / mu_f - r3 / float(np.linalg.norm(r3))
    ecc = float(np.linalg.norm(e_vec))
    period = 2.0 * math.pi * math.sqrt(a_semi**3 / mu_f)
    rf, vf = traj.positions[-1], traj.velocities[-1]
    rf3 = np.append(rf, 0.0) if rf.size == 2 else rf
    vf3 = np.append(vf, 0.0) if vf.size == 2 else vf
    ef = np.cross(vf3, np.cross(rf3, vf3)) / mu_f - rf3 / float(np.linalg.norm(rf3))
    return KeplerOrbitResult(
        trajectory=traj,
        mu=mu_f,
        specific_energy=eps,
        semi_major_axis=a_semi,
        eccentricity_vector=e_vec,
        eccentricity=ecc,
        period=period,
        kepler_third_law_ratio=period**2 / a_semi**3,
        max_rel_energy_drift=traj.max_rel_energy_drift,
        max_angular_momentum_drift=float(traj.max_angular_momentum_drift or 0.0),
        final_eccentricity_error=float(np.linalg.norm(ef - e_vec)),
    )


# --------------------------------------------------------------------------- 1-D quantum solver
@dataclass(frozen=True)
class QuantumSpectrumResult:
    x_grid: np.ndarray
    dx: float
    eigenvalues: np.ndarray
    eigenfunctions: np.ndarray  # shape (n_grid, n_states), columns L2-normalised


@dataclass(frozen=True)
class QuantumVerificationResult:
    system: str
    analytical_energies: np.ndarray
    numerical_energies: np.ndarray
    max_rel_error: float
    spectrum: QuantumSpectrumResult


def solve_1d_schrodinger_fd(
    x_grid: Sequence[float],
    potential_v: Sequence[float] | Callable[[np.ndarray], np.ndarray],
    *,
    hbar: float = 1.0,
    mass: float = 1.0,
    n_states: int = 5,
) -> QuantumSpectrumResult:
    """Lowest eigenpairs of ``-hbar^2/(2m) psi'' + V psi = E psi`` (Dirichlet ends, uniform grid)."""
    x = _vec("x_grid", x_grid)
    if x.size < 3:
        raise ValueError("x_grid needs at least 3 points")
    dxs = np.diff(x)
    dx = float(dxs[0])
    if dx <= 0.0 or not np.allclose(dxs, dx, rtol=1e-9, atol=0.0):
        raise ValueError("x_grid must be strictly increasing and uniform")
    v = np.asarray(potential_v(x) if callable(potential_v) else potential_v, dtype=float)
    if v.shape != x.shape or not np.all(np.isfinite(v)):
        raise ValueError("potential_v must be finite and match x_grid")
    hb = _positive("hbar", hbar)
    m = _positive("mass", mass)
    if isinstance(n_states, bool) or not isinstance(n_states, (int, np.integer)) or not 1 <= n_states <= x.size:
        raise ValueError("n_states must be an integer in [1, len(x_grid)]")
    n_states = int(n_states)
    diag = hb * hb / (m * dx * dx) + v
    off = -hb * hb / (2.0 * m * dx * dx)
    h = np.diag(diag) + off * (np.eye(x.size, k=1) + np.eye(x.size, k=-1))
    evals, evecs = np.linalg.eigh(h)
    psi = evecs[:, :n_states].copy()
    norms = np.sqrt(np.sum(psi * psi, axis=0) * dx)
    psi /= norms
    for j in range(n_states):  # deterministic sign: first significant lobe positive
        idx = int(np.argmax(np.abs(psi[:, j]) > 1e-8 * np.max(np.abs(psi[:, j]))))
        if psi[idx, j] < 0:
            psi[:, j] = -psi[:, j]
    return QuantumSpectrumResult(x, dx, evals[:n_states].copy(), psi)


def solve_infinite_square_well(
    width_l: float = 1.0, n_grid: int = 400, n_states: int = 5, hbar: float = 1.0, mass: float = 1.0
) -> QuantumVerificationResult:
    """Interior grid of ``(0, L)``; compares to ``E_n = (n pi hbar)^2 / (2 m L^2)``."""
    length = _positive("width_l", width_l)
    if isinstance(n_grid, bool) or not isinstance(n_grid, int) or n_grid < 3:
        raise ValueError("n_grid must be an integer >= 3")
    dx = length / (n_grid + 1)
    x = dx * np.arange(1, n_grid + 1)
    spec = solve_1d_schrodinger_fd(x, np.zeros(n_grid), hbar=hbar, mass=mass, n_states=n_states)
    n = np.arange(1, int(n_states) + 1)
    exact = (n * math.pi * hbar) ** 2 / (2.0 * mass * length**2)
    return QuantumVerificationResult(
        "infinite_square_well", exact, spec.eigenvalues, float(np.max(np.abs(spec.eigenvalues - exact) / exact)), spec
    )


def solve_quantum_harmonic_oscillator(
    omega: float = 1.0, mass: float = 1.0, hbar: float = 1.0, x_max: float = 8.0, n_grid: int = 401, n_states: int = 5
) -> QuantumVerificationResult:
    """``V = m w^2 x^2 / 2`` on ``[-x_max, x_max]``; compares to ``E_n = (n + 1/2) hbar w``."""
    w = _positive("omega", omega)
    m = _positive("mass", mass)
    xm = _positive("x_max", x_max)
    if isinstance(n_grid, bool) or not isinstance(n_grid, int) or n_grid < 3:
        raise ValueError("n_grid must be an integer >= 3")
    x = np.linspace(-xm, xm, n_grid)
    spec = solve_1d_schrodinger_fd(x, 0.5 * m * w * w * x * x, hbar=hbar, mass=m, n_states=n_states)
    exact = (np.arange(int(n_states)) + 0.5) * hbar * w
    return QuantumVerificationResult(
        "harmonic_oscillator", exact, spec.eigenvalues, float(np.max(np.abs(spec.eigenvalues - exact) / exact)), spec
    )


# --------------------------------------------------------------------------- thermodynamics
def ideal_gas_law(
    *,
    p: float | None = None,
    v: float | None = None,
    n: float | None = None,
    t: float | None = None,
    r_gas: float = R_GAS,
) -> dict[str, float]:
    """Solve ``P V = n R T`` for the single omitted variable (SI units)."""
    values = {"p": p, "v": v, "n": n, "t": t}
    missing = [k for k, val in values.items() if val is None]
    if len(missing) != 1:
        raise ValueError(f"exactly one of p, v, n, t must be omitted, got omitted={missing}")
    r = _positive("r_gas", r_gas)
    known = {k: _positive(k, val) for k, val in values.items() if val is not None}
    target = missing[0]
    if target == "p":
        known["p"] = known["n"] * r * known["t"] / known["v"]
    elif target == "v":
        known["v"] = known["n"] * r * known["t"] / known["p"]
    elif target == "n":
        known["n"] = known["p"] * known["v"] / (r * known["t"])
    else:
        known["t"] = known["p"] * known["v"] / (known["n"] * r)
    return {k: known[k] for k in ("p", "v", "n", "t")}


@dataclass(frozen=True)
class AdiabaticResult:
    p1: float
    v1: float
    v2: float
    gamma: float
    p2: float
    t2: float | None
    work_by_gas: float
    invariant_1: float
    invariant_2: float
    invariant_rel_error: float
    invariant_conserved: bool


def adiabatic_process(p1: float, v1: float, v2: float, gamma: float, t1: float | None = None) -> AdiabaticResult:
    """Reversible adiabat: ``P V^gamma`` constant; ``W = (p1 v1 - p2 v2) / (gamma - 1)``."""
    p1f, v1f, v2f = _positive("p1", p1), _positive("v1", v1), _positive("v2", v2)
    g = _finite("gamma", gamma)
    if g <= 1.0:
        raise ValueError("gamma must be > 1")
    p2 = p1f * (v1f / v2f) ** g
    t2 = None if t1 is None else _positive("t1", t1) * (v1f / v2f) ** (g - 1.0)
    inv1, inv2 = p1f * v1f**g, p2 * v2f**g
    err = abs(inv1 - inv2) / inv1
    return AdiabaticResult(p1f, v1f, v2f, g, p2, t2, (p1f * v1f - p2 * v2f) / (g - 1.0), inv1, inv2, err, err < 1e-12)


def carnot_efficiency(t_cold_k: float, t_hot_k: float) -> float:
    tc, th = _positive("t_cold_k", t_cold_k), _positive("t_hot_k", t_hot_k)
    if tc >= th:
        raise ValueError("t_cold_k must be strictly below t_hot_k")
    return 1.0 - tc / th


def ideal_gas_entropy_change(
    n_moles: float, cv_molar: float, t1_k: float, t2_k: float, v1: float, v2: float, r_gas: float = R_GAS
) -> float:
    """``dS = n (Cv ln(T2/T1) + R ln(V2/V1))`` for an ideal gas."""
    n = _positive("n_moles", n_moles)
    cv = _positive("cv_molar", cv_molar)
    t1, t2 = _positive("t1_k", t1_k), _positive("t2_k", t2_k)
    va, vb = _positive("v1", v1), _positive("v2", v2)
    r = _positive("r_gas", r_gas)
    return n * (cv * math.log(t2 / t1) + r * math.log(vb / va))


# --------------------------------------------------------------------------- electromagnetism
@dataclass(frozen=True)
class CoulombFieldResult:
    eval_point: np.ndarray
    e_field: np.ndarray
    potential: float
    charge_count: int


def coulomb_electric_field_3d(
    point_charges: Sequence[tuple[float, Sequence[float]]], eval_point: Sequence[float], k_e: float = K_E
) -> CoulombFieldResult:
    """Superposed field vector and scalar potential; fails closed on the ``r = 0`` singularity."""
    pt = _vec("eval_point", eval_point, 3)
    k = _positive("k_e", k_e)
    if len(point_charges) == 0:
        raise ValueError("point_charges must be non-empty")
    field_v = np.zeros(3)
    pot = 0.0
    for i, item in enumerate(point_charges):
        q, pos = item
        q = _finite(f"point_charges[{i}].q", q)
        rq = _vec(f"point_charges[{i}].position", pos, 3)
        sep = pt - rq
        dist = float(np.linalg.norm(sep))
        if dist == 0.0:
            raise ValueError(f"evaluation point coincides with charge {i} (singularity)")
        field_v += k * q * sep / dist**3
        pot += k * q / dist
    return CoulombFieldResult(pt, field_v, pot, len(point_charges))


@dataclass(frozen=True)
class LorentzForceResult:
    f_electric: np.ndarray
    f_magnetic: np.ndarray
    f_total: np.ndarray
    magnetic_power: float


def lorentz_force_3d(
    charge_q: float, e_field: Sequence[float], velocity: Sequence[float], b_field: Sequence[float]
) -> LorentzForceResult:
    q = _finite("charge_q", charge_q)
    e, v, b = _vec("e_field", e_field, 3), _vec("velocity", velocity, 3), _vec("b_field", b_field, 3)
    f_e = q * e
    f_m = q * np.cross(v, b)
    return LorentzForceResult(f_e, f_m, f_e + f_m, float(np.dot(f_m, v)))


# --------------------------------------------------------------------------- Physics-Comp-10 suite
@dataclass(frozen=True)
class LabTaskResult:
    task_id: str
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class LabSuiteReport:
    suite: str
    results: tuple[LabTaskResult, ...]
    passed_count: int
    total: int
    all_passed: bool
    generated_at_et: str


def _raises(exc: type[BaseException], fn: Callable[[], object]) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _phy01() -> tuple[bool, str]:
    w = 2.0
    res = velocity_verlet_integrate([1.0], [0.0], lambda x: -w * w * x, lambda x: 0.5 * w * w * float(x @ x), 1e-3, 20000)
    exact = np.cos(w * res.times)
    err = float(np.max(np.abs(res.positions[:, 0] - exact)))
    return res.max_rel_energy_drift < 1e-6 and err < 1e-4, f"drift={res.max_rel_energy_drift:.2e} err={err:.2e}"


def _phy02() -> tuple[bool, str]:
    k = simulate_kepler_orbit([1.0, 0.0], [0.0, 0.8], mu=1.0, dt=1e-3, steps=20000)
    ok = k.max_rel_energy_drift < 1e-5 and k.max_angular_momentum_drift < 1e-12
    return ok, f"dE/E={k.max_rel_energy_drift:.2e} dL={k.max_angular_momentum_drift:.2e}"


def _phy03() -> tuple[bool, str]:
    k = simulate_kepler_orbit([1.0, 0.0], [0.0, 0.8], mu=1.0, dt=1e-3, steps=10)
    a_exp = 1.0 / (2.0 - 0.64)
    ok = abs(k.semi_major_axis - a_exp) < 1e-12 and abs(k.eccentricity - 0.36) < 1e-12
    ok = ok and abs(k.kepler_third_law_ratio - 4.0 * math.pi**2) < 1e-9
    ok = ok and abs(k.period - 2.0 * math.pi * a_exp**1.5) < 1e-12
    ok = ok and _raises(ValueError, lambda: simulate_kepler_orbit([1.0, 0.0], [0.0, 2.0]))
    return ok, f"a={k.semi_major_axis:.6f} e={k.eccentricity:.6f}"


def _phy04() -> tuple[bool, str]:
    q = solve_infinite_square_well(1.0, 400, 5)
    ok = q.max_rel_error < 5e-4
    psi = q.spectrum.eigenfunctions
    gram = psi.T @ psi * q.spectrum.dx
    ok = ok and float(np.max(np.abs(gram - np.eye(5)))) < 1e-10
    return ok, f"max rel err={q.max_rel_error:.2e}"


def _phy05() -> tuple[bool, str]:
    q = solve_quantum_harmonic_oscillator(1.0, 1.0, 1.0, 8.0, 401, 5)
    return q.max_rel_error < 1e-3, f"max rel err={q.max_rel_error:.2e}"


def _phy06() -> tuple[bool, str]:
    sol = ideal_gas_law(p=101325.0, v=0.0224, n=1.0)
    ok = abs(sol["t"] - 101325.0 * 0.0224 / R_GAS) < 1e-9
    ad = adiabatic_process(1.0e5, 1.0e-3, 0.5e-3, 1.4, t1=300.0)
    ok = ok and ad.invariant_conserved and abs(ad.t2 - 300.0 * 2.0**0.4) < 1e-9
    ok = ok and _raises(ValueError, lambda: ideal_gas_law(p=1.0, v=1.0))
    return ok, f"T={sol['t']:.3f} K, invariant err={ad.invariant_rel_error:.1e}"


def _phy07() -> tuple[bool, str]:
    eta = carnot_efficiency(300.0, 600.0)
    ds = ideal_gas_entropy_change(1.0, 1.5 * R_GAS, 300.0, 300.0, 1.0, 2.0)
    ok = abs(eta - 0.5) < 1e-15 and abs(ds - R_GAS * math.log(2.0)) < 1e-12
    ok = ok and _raises(ValueError, lambda: carnot_efficiency(600.0, 300.0))
    ok = ok and _raises(ValueError, lambda: carnot_efficiency(300.0, 300.0))
    return ok, f"eta={eta:.3f}"


def _phy08() -> tuple[bool, str]:
    dip = [(1e-9, (1.0, 0.0, 0.0)), (-1e-9, (-1.0, 0.0, 0.0))]
    on_axis = coulomb_electric_field_3d(dip, (0.0, 0.0, 0.0))
    single = coulomb_electric_field_3d([(1e-9, (0.0, 0.0, 0.0))], (2.0, 0.0, 0.0))
    ok = abs(single.e_field[0] - K_E * 1e-9 / 4.0) < 1e-9 and abs(single.potential - K_E * 1e-9 / 2.0) < 1e-9
    ok = ok and abs(on_axis.e_field[0] + 2.0 * K_E * 1e-9) < 1e-9 and abs(on_axis.potential) < 1e-12
    ok = ok and _raises(ValueError, lambda: coulomb_electric_field_3d(dip, (1.0, 0.0, 0.0)))
    return ok, f"E_axis={on_axis.e_field[0]:.4f} N/C"


def _phy09() -> tuple[bool, str]:
    lf = lorentz_force_3d(1.6e-19, (1.0, 2.0, 3.0), (1.0e5, -2.0e5, 3.0e4), (0.1, 0.2, -0.3))
    ok = abs(lf.magnetic_power) < 1e-12 * float(np.linalg.norm(lf.f_magnetic) * np.linalg.norm([1.0e5, -2.0e5, 3.0e4])) and np.allclose(lf.f_total, lf.f_electric + lf.f_magnetic)
    ok = ok and np.allclose(lf.f_magnetic, 1.6e-19 * np.cross([1.0e5, -2.0e5, 3.0e4], [0.1, 0.2, -0.3]))
    return ok, f"P_mag={lf.magnetic_power:.1e}"


def _phy10() -> tuple[bool, str]:
    ok = DIM_FORCE == DIM_MASS * DIM_ACCELERATION and DIM_ENERGY == DIM_FORCE * DIM_LENGTH
    ok = ok and DIM_POWER * DIM_TIME == DIM_ENERGY and DIM_PRESSURE * (DIM_LENGTH**3) == DIM_ENERGY
    ok = ok and DIM_ENTROPY * DIM_TEMPERATURE == DIM_ENERGY and DIM_ANGULAR_MOMENTUM == DIM_ENERGY * DIM_TIME
    ok = ok and (DIM_VELOCITY / DIM_VELOCITY).is_dimensionless() and DIM_ELECTRIC_FIELD * DIM_CHARGE == DIM_FORCE
    ok = ok and DIM_MAGNETIC_FIELD * DIM_CHARGE * DIM_VELOCITY == DIM_FORCE
    m = PhysicalQuantity(2.0, DIM_MASS)
    a = PhysicalQuantity(3.0, DIM_ACCELERATION)
    ok = ok and (m * a).dim == DIM_FORCE and abs((m * a).value - 6.0) < 1e-15
    ok = ok and _raises(DimensionalAnalysisError, lambda: m + a)
    ok = ok and _raises(DimensionalAnalysisError, lambda: assert_dimensionally_consistent(DIM_ENERGY, DIM_FORCE, "E=F"))
    assert_dimensionally_consistent(m * a, PhysicalQuantity(1.0, DIM_FORCE), "F=ma")
    return ok, "SI 7-vector algebra and mismatch rejection"


_SUITE: tuple[tuple[str, str, Callable[[], tuple[bool, str]]], ...] = (
    ("PHY-01", "Velocity-Verlet harmonic oscillator", _phy01),
    ("PHY-02", "Kepler energy and angular-momentum conservation", _phy02),
    ("PHY-03", "Kepler elements and third law", _phy03),
    ("PHY-04", "Infinite square well spectrum and orthonormality", _phy04),
    ("PHY-05", "Quantum harmonic oscillator spectrum", _phy05),
    ("PHY-06", "Ideal gas law and adiabatic invariant", _phy06),
    ("PHY-07", "Carnot efficiency and ideal-gas entropy", _phy07),
    ("PHY-08", "Coulomb 3-D superposition and singularity", _phy08),
    ("PHY-09", "Lorentz force and zero magnetic power", _phy09),
    ("PHY-10", "SI dimensional-analysis gate", _phy10),
)


def run_physics_comp_10_suite() -> LabSuiteReport:
    """Run the 10 deterministic Physics-Comp-10 verification tasks."""
    results: list[LabTaskResult] = []
    for task_id, name, fn in _SUITE:
        try:
            ok, detail = fn()
        except Exception as exc:  # a crashing task is a failed task, never a crash
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(LabTaskResult(task_id, name, bool(ok), detail))
    passed = sum(r.passed for r in results)
    return LabSuiteReport("Physics-Comp-10", tuple(results), passed, len(results), passed == len(results), et_now_iso())


# --------------------------------------------------------------------------- horizontal export
_PHYSICS_ASSETS: tuple[tuple[str, str, str, str], ...] = (
    ("physics.si_dimensional_analysis_gate", "SI dimensional-analysis gate",
     "Seven-exponent SI dimension algebra with fail-closed equation consistency checks.",
     "dimensional_analysis_gate"),
    ("physics.symplectic_verlet_integrator", "Symplectic velocity-Verlet integrator",
     "d-dimensional velocity-Verlet with energy and angular-momentum drift diagnostics.",
     "symplectic_conservation_check"),
    ("physics.fd_schrodinger_1d_solver", "1-D finite-difference Schrodinger solver",
     "Tridiagonal Hamiltonian eigensolver verified against analytic well and oscillator spectra.",
     "physics_comp_10_suite"),
)


def export_physics_horizontal_assets(
    registry: DomainRegistry | None = None, suite_report: LabSuiteReport | None = None
) -> dict[str, Any]:
    """Publish verified physics capabilities to ``registry`` or return the export payload.

    Fail-closed: a suite that is not 10/10 raises :class:`ValidationGateError`.  Evidence is
    timestamp-free so repeated export is idempotent.
    """
    report = suite_report if suite_report is not None else run_physics_comp_10_suite()
    if report.suite != "Physics-Comp-10" or not report.all_passed or report.passed_count != report.total:
        raise ValidationGateError("Physics-Comp-10 suite must pass fully before horizontal export")
    evidence = {
        "verified": True,
        "experiment_id": "physics-comp-10-v1",
        "verification_receipt": compute_digest([[r.task_id, r.passed] for r in report.results]),
        "evidence_score": report.passed_count / report.total,
        "independent_validation": True,
        "validation_method": "analytic_solution_cross_checks_and_conservation_laws",
        "suite": report.suite,
        "passed_count": report.passed_count,
        "total": report.total,
    }
    digest = compute_digest(evidence)
    published: list[str] = []
    if registry is not None:
        if "physics" not in registry or not set(PHYSICS_LAB_MANIFEST.verification_gates) <= set(
            registry.get("physics").verification_gates
        ):
            registry.register(copy.deepcopy(PHYSICS_LAB_MANIFEST), replace="physics" in registry)
        for cap_id, title, summary, gate in _PHYSICS_ASSETS:
            registry.publish_to_horizontal_library(
                "physics", cap_id, title, summary, evidence, gate, asset_type="verified_capability"
            )
            published.append(cap_id)
    return {
        "domain_id": "physics",
        "assets": [
            {"capability_id": c, "title": t, "summary": s, "verification_gate": g} for c, t, s, g in _PHYSICS_ASSETS
        ],
        "published_capability_ids": published,
        "evidence": evidence,
        "evidence_digest": digest,
        "verified": True,
        "generated_at_et": et_now_iso(),
    }
