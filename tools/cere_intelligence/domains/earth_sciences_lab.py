"""Earth-sciences lab: ISA atmosphere, radiative balance, seismology, hydrology.

Research and simulation only.  Pure Python ``math`` + NumPy; no scipy, no network, no live
execution.  Timestamps are US Eastern Time.  Heavy storage lives on the UGREEN NAS.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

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

EARTH_SCIENCES_STORAGE_ROOT = "/mnt/nas/Models/cere-intelligence-library/domains/earth_sciences"

# --------------------------------------------------------------------------- manifest
EARTH_SCIENCES_LAB_MANIFEST: DomainManifest = DomainManifest(
    domain_id="earth_sciences",
    parent=None,
    version="1.0.0",
    ontology={
        "concepts": ["climate", "geology", "ocean", "atmosphere", "aquifer", "seismic_wave", "soil_moisture"],
        "relations": ["drives", "erodes", "feeds_back", "propagates_through", "recharges"],
    },
    shared_capabilities=["numerical_verification", "evidence_tracking", "symbolic_reasoning"],
    specialist_capabilities=[
        "isa_1976_atmosphere",
        "planetary_radiative_equilibrium",
        "seismic_epicenter_trilateration",
        "moment_magnitude",
        "darcy_groundwater_flux",
        "root_zone_water_balance",
    ],
    data_sources=[{"name": "icao_isa_1976_constants", "kind": "embedded_table", "network": False}],
    math_engines=["barometric_layer_equations", "stefan_boltzmann_balance", "gauss_newton_least_squares"],
    simulators=["daily_soil_water_balance_simulator"],
    verification_gates=[
        "earth_comp_10_suite",
        "hydrologic_mass_conservation",
        "seismology_trilateration_residual",
    ],
    permissions=DomainPermissions(live_execution=False),
    storage_root=EARTH_SCIENCES_STORAGE_ROOT,
    benchmarks=["Earth-Comp-10"],
).validate()


# --------------------------------------------------------------------------- helpers
class SeismologyError(ValueError):
    """Seismic geometry or inputs are degenerate or invalid (fail-closed)."""


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _positive(name: str, value: Any) -> float:
    v = _finite(name, value)
    if v <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return v


def _nonneg(name: str, value: Any) -> float:
    v = _finite(name, value)
    if v < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return v


# --------------------------------------------------------------------------- ISA atmosphere
G0 = 9.80665  # m / s^2
R_AIR = 287.05287  # J / (kg K)
GAMMA_AIR = 1.4
ISA_P0 = 101325.0  # Pa
ISA_T0 = 288.15  # K
ISA_MAX_ALTITUDE_M = 51000.0

# (name, base altitude m, lapse rate K/m)
_ISA_LAYERS: tuple[tuple[str, float, float], ...] = (
    ("troposphere", 0.0, -0.0065),
    ("tropopause_isothermal", 11000.0, 0.0),
    ("stratosphere_1", 20000.0, 0.0010),
    ("stratosphere_2", 32000.0, 0.0028),
    ("stratopause_isothermal", 47000.0, 0.0),
)


def _isa_bases() -> tuple[tuple[float, float, float], ...]:
    """(base temperature K, base pressure Pa) per layer, chained from sea level."""
    bases: list[tuple[float, float, float]] = []
    t_b, p_b = ISA_T0, ISA_P0
    for i, (_, h_b, lapse) in enumerate(_ISA_LAYERS):
        bases.append((h_b, t_b, p_b))
        if i + 1 < len(_ISA_LAYERS):
            dh = _ISA_LAYERS[i + 1][1] - h_b
            if lapse == 0.0:
                p_b = p_b * math.exp(-G0 * dh / (R_AIR * t_b))
            else:
                t_next = t_b + lapse * dh
                p_b = p_b * (t_next / t_b) ** (-G0 / (lapse * R_AIR))
                t_b = t_next
    return tuple(bases)


_ISA_BASES = _isa_bases()


@dataclass(frozen=True)
class ISAState:
    altitude_m: float
    layer_name: str
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    speed_of_sound_m_s: float


def isa_atmosphere_profile(altitude_m: float) -> ISAState:
    """ICAO / ISA-1976 state at geopotential altitude ``0 <= h <= 51 km``."""
    h = _finite("altitude_m", altitude_m)
    if not 0.0 <= h <= ISA_MAX_ALTITUDE_M:
        raise ValueError(f"altitude_m must lie in [0, {ISA_MAX_ALTITUDE_M}], got {altitude_m!r}")
    idx = 0
    for i, (_, h_b, _) in enumerate(_ISA_LAYERS):
        if h >= h_b:
            idx = i
    name, _, lapse = _ISA_LAYERS[idx]
    h_b, t_b, p_b = _ISA_BASES[idx]
    dh = h - h_b
    if lapse == 0.0:
        t = t_b
        p = p_b * math.exp(-G0 * dh / (R_AIR * t_b))
    else:
        t = t_b + lapse * dh
        p = p_b * (t / t_b) ** (-G0 / (lapse * R_AIR))
    return ISAState(h, name, t, p, p / (R_AIR * t), math.sqrt(GAMMA_AIR * R_AIR * t))


# --------------------------------------------------------------------------- radiative balance
SIGMA_SB = 5.670374419e-8  # W / (m^2 K^4)


@dataclass(frozen=True)
class RadiativeEquilibriumResult:
    solar_constant_w_m2: float
    albedo: float
    emissivity: float
    greenhouse_emissivity: float
    absorbed_flux_w_m2: float
    t_eq_k: float
    t_surface_k: float
    greenhouse_warming_k: float
    surface_emitted_flux_w_m2: float
    toa_balance_residual_w_m2: float


def planetary_radiative_equilibrium(
    solar_constant_w_m2: float = 1361.0,
    albedo: float = 0.30,
    emissivity: float = 1.0,
    sigma: float = SIGMA_SB,
    greenhouse_emissivity: float = 0.0,
) -> RadiativeEquilibriumResult:
    """Zero-dimensional energy balance with an optional single-layer greenhouse atmosphere.

    ``F_abs = S0 (1 - A) / 4``; ``T_eq = (F_abs / (emissivity * sigma))^(1/4)``.  A single
    fully-absorbing-in-the-infrared layer of emissivity ``g`` gives
    ``T_surf = T_eq / (1 - g / 2)^(1/4)`` (``g = 0`` reproduces ``T_eq``).
    """
    s0 = _positive("solar_constant_w_m2", solar_constant_w_m2)
    a = _finite("albedo", albedo)
    if not 0.0 <= a < 1.0:
        raise ValueError("albedo must lie in [0, 1)")
    eps = _finite("emissivity", emissivity)
    if not 0.0 < eps <= 1.0:
        raise ValueError("emissivity must lie in (0, 1]")
    sg = _positive("sigma", sigma)
    g = _finite("greenhouse_emissivity", greenhouse_emissivity)
    if not 0.0 <= g < 1.0:
        raise ValueError("greenhouse_emissivity must lie in [0, 1)")
    f_abs = s0 * (1.0 - a) / 4.0
    t_eq = (f_abs / (eps * sg)) ** 0.25
    t_surf = t_eq / (1.0 - g / 2.0) ** 0.25
    # Top-of-atmosphere emission of the one-layer system equals eps * sigma * T_eq^4
    # (surface transmitted + layer upward emission), i.e. the absorbed flux at equilibrium.
    toa_out = eps * sg * (t_surf**4) * (1.0 - g / 2.0)
    return RadiativeEquilibriumResult(s0, a, eps, g, f_abs, t_eq, t_surf, t_surf - t_eq, eps * sg * t_surf**4, f_abs - toa_out)


@dataclass(frozen=True)
class RadiativeForcingResult:
    delta_f_w_m2: float
    climate_sensitivity_lambda: float
    delta_t_k: float


def radiative_forcing_response(delta_f_w_m2: float, climate_sensitivity_lambda: float = 0.8) -> RadiativeForcingResult:
    """Linear response ``dT = lambda dF`` (lambda in K / (W m^-2))."""
    df = _finite("delta_f_w_m2", delta_f_w_m2)
    lam = _positive("climate_sensitivity_lambda", climate_sensitivity_lambda)
    return RadiativeForcingResult(df, lam, lam * df)


def co2_radiative_forcing(co2_ppm: float, ref_co2_ppm: float = 280.0, coefficient: float = 5.35) -> float:
    """Myhre et al. logarithmic law ``dF = 5.35 ln(C / C0)`` in W m^-2."""
    return _positive("coefficient", coefficient) * math.log(_positive("co2_ppm", co2_ppm) / _positive("ref_co2_ppm", ref_co2_ppm))


# --------------------------------------------------------------------------- seismology
def ps_arrival_distance(delta_t_s: float, v_p_km_s: float = 6.0, v_s_km_s: float = 3.5) -> float:
    """Epicentral distance (km) from the S-minus-P time: ``d = dt / (1/Vs - 1/Vp)``."""
    dt = _nonneg("delta_t_s", delta_t_s)
    vp, vs = _positive("v_p_km_s", v_p_km_s), _positive("v_s_km_s", v_s_km_s)
    if vp <= vs:
        raise ValueError("v_p_km_s must exceed v_s_km_s")
    return dt / (1.0 / vs - 1.0 / vp)


@dataclass(frozen=True)
class EpicenterResult:
    x_km: float
    y_km: float
    rms_residual_km: float
    max_residual_km: float
    station_count: int
    iterations: int
    linearized_x_km: float
    linearized_y_km: float

    @property
    def position(self) -> tuple[float, float]:
        return (self.x_km, self.y_km)


def _residuals(p: np.ndarray, xy: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.linalg.norm(xy - p, axis=1) - d


def trilaterate_epicenter_2d(stations: Sequence[tuple[float, float, float]], tol: float = 1e-6) -> EpicenterResult:
    """Epicentre from ``(x_km, y_km, distance_km)`` stations.

    Linear least squares on pairwise-differenced circle equations seeds a damped Gauss-Newton
    refinement of ``||p - s_i|| - d_i``.  Collinear (rank-deficient) geometry fails closed.
    """
    if len(stations) < 3:
        raise SeismologyError("at least 3 stations are required")
    rows: list[tuple[float, float, float]] = []
    for i, st in enumerate(stations):
        if len(st) != 3:
            raise SeismologyError(f"stations[{i}] must be (x_km, y_km, distance_km)")
        x, y, dist = (_finite(f"stations[{i}][{j}]", st[j]) for j in range(3))
        if dist < 0.0:
            raise SeismologyError(f"stations[{i}] has a negative distance")
        rows.append((x, y, dist))
    tol_f = _positive("tol", tol)
    arr = np.array(rows, dtype=float)
    xy, d = arr[:, :2], arr[:, 2]
    a_mat = 2.0 * (xy[1:] - xy[0])
    b_vec = d[0] ** 2 - d[1:] ** 2 + np.sum(xy[1:] ** 2, axis=1) - np.sum(xy[0] ** 2)
    sv = np.linalg.svd(a_mat, compute_uv=False)
    if sv[0] == 0.0 or sv[-1] / sv[0] < 1e-8:
        raise SeismologyError("stations are collinear or coincident: epicentre is not uniquely determined")
    p = np.linalg.lstsq(a_mat, b_vec, rcond=None)[0]
    lin = p.copy()
    cost = float(np.sum(_residuals(p, xy, d) ** 2))
    lam = 1e-9
    iterations = 0
    for iterations in range(1, 101):
        diff = p - xy
        dist = np.linalg.norm(diff, axis=1)
        safe = np.where(dist > 1e-12, dist, 1.0)
        jac = diff / safe[:, None]
        res = dist - d
        jtj = jac.T @ jac
        step = -np.linalg.solve(jtj + lam * np.eye(2), jac.T @ res)
        alpha = 1.0
        accepted = False
        for _ in range(30):
            cand = p + alpha * step
            new_cost = float(np.sum(_residuals(cand, xy, d) ** 2))
            if new_cost <= cost:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        moved = float(np.linalg.norm(cand - p))
        p, cost = cand, new_cost
        if moved < tol_f * 1e-3:
            break
    res = _residuals(p, xy, d)
    return EpicenterResult(
        x_km=float(p[0]),
        y_km=float(p[1]),
        rms_residual_km=float(np.sqrt(np.mean(res**2))),
        max_residual_km=float(np.max(np.abs(res))),
        station_count=len(rows),
        iterations=iterations,
        linearized_x_km=float(lin[0]),
        linearized_y_km=float(lin[1]),
    )


@dataclass(frozen=True)
class MomentMagnitudeResult:
    seismic_moment_dyn_cm: float
    seismic_moment_n_m: float
    mw: float


def hanks_kanamori_moment_magnitude(
    seismic_moment_dyn_cm: float | None = None, *, seismic_moment_n_m: float | None = None
) -> MomentMagnitudeResult:
    """``Mw = (2/3) log10(M0 [dyn cm]) - 10.7``; ``1 N m = 1e7 dyn cm``."""
    if (seismic_moment_dyn_cm is None) == (seismic_moment_n_m is None):
        raise ValueError("provide exactly one of seismic_moment_dyn_cm or seismic_moment_n_m")
    if seismic_moment_dyn_cm is not None:
        m0 = _positive("seismic_moment_dyn_cm", seismic_moment_dyn_cm)
    else:
        m0 = _positive("seismic_moment_n_m", seismic_moment_n_m) * 1.0e7
    return MomentMagnitudeResult(m0, m0 / 1.0e7, (2.0 / 3.0) * math.log10(m0) - 10.7)


# --------------------------------------------------------------------------- hydrology
@dataclass(frozen=True)
class DarcyFluxResult:
    hydraulic_conductivity_m_s: float
    hydraulic_gradient: float
    darcy_flux_m_s: float
    discharge_m3_s: float | None
    seepage_velocity_m_s: float | None


def darcy_groundwater_flux(
    hydraulic_conductivity_m_s: float,
    dh_m: float,
    dl_m: float,
    *,
    area_m2: float | None = None,
    porosity: float | None = None,
) -> DarcyFluxResult:
    """``q = -K dh/dl``; ``Q = q A``; seepage velocity ``v = q / n`` (flow runs down-gradient)."""
    k = _positive("hydraulic_conductivity_m_s", hydraulic_conductivity_m_s)
    dh = _finite("dh_m", dh_m)
    dl = _positive("dl_m", dl_m)
    area = None if area_m2 is None else _positive("area_m2", area_m2)
    n = None
    if porosity is not None:
        n = _finite("porosity", porosity)
        if not 0.0 < n <= 1.0:
            raise ValueError("porosity must lie in (0, 1]")
    grad = dh / dl
    q = -k * grad
    return DarcyFluxResult(k, grad, q, None if area is None else q * area, None if n is None else q / n)


@dataclass(frozen=True)
class SoilWaterBalanceResult:
    days: int
    storage_mm: tuple[float, ...]  # length days + 1 (initial storage first)
    actual_et_mm: tuple[float, ...]
    runoff_mm: tuple[float, ...]
    drainage_mm: tuple[float, ...]
    total_precip_mm: float
    total_irrigation_mm: float
    total_et_mm: float
    total_runoff_mm: float
    total_drainage_mm: float
    initial_storage_mm: float
    final_storage_mm: float
    mass_balance_error_mm: float
    mass_conserved: bool


def simulate_root_zone_water_balance(
    precip_mm: Sequence[float],
    pet_mm: Sequence[float],
    *,
    initial_storage_mm: float,
    max_storage_mm: float,
    wilting_point_mm: float = 0.0,
    irrigation_mm: Sequence[float] | None = None,
    drainage_fraction: float = 0.2,
) -> SoilWaterBalanceResult:
    """Daily bucket model: water-limited ET, overflow runoff, then fractional deep drainage."""
    p = [_nonneg(f"precip_mm[{i}]", v) for i, v in enumerate(precip_mm)]
    pet = [_nonneg(f"pet_mm[{i}]", v) for i, v in enumerate(pet_mm)]
    if not p or len(p) != len(pet):
        raise ValueError("precip_mm and pet_mm must be non-empty and the same length")
    irr = [0.0] * len(p) if irrigation_mm is None else [_nonneg(f"irrigation_mm[{i}]", v) for i, v in enumerate(irrigation_mm)]
    if len(irr) != len(p):
        raise ValueError("irrigation_mm must match precip_mm in length")
    smax = _positive("max_storage_mm", max_storage_mm)
    wp = _nonneg("wilting_point_mm", wilting_point_mm)
    if wp > smax:
        raise ValueError("wilting_point_mm must not exceed max_storage_mm")
    s0 = _nonneg("initial_storage_mm", initial_storage_mm)
    if s0 > smax:
        raise ValueError("initial_storage_mm must not exceed max_storage_mm")
    frac = _finite("drainage_fraction", drainage_fraction)
    if not 0.0 <= frac <= 1.0:
        raise ValueError("drainage_fraction must lie in [0, 1]")
    s = s0
    storage, et_a, runoff, drain = [s0], [], [], []
    for day in range(len(p)):
        avail = s + p[day] + irr[day]
        et = min(pet[day], max(0.0, avail - wp))
        after_et = avail - et
        ro = max(0.0, after_et - smax)
        capped = min(after_et, smax)
        dr = frac * max(0.0, capped - wp)
        s = capped - dr
        et_a.append(et)
        runoff.append(ro)
        drain.append(dr)
        storage.append(s)
    inflow = math.fsum(p) + math.fsum(irr)
    outflow = math.fsum(et_a) + math.fsum(runoff) + math.fsum(drain)
    err = (s - s0) - (inflow - outflow)
    return SoilWaterBalanceResult(
        days=len(p),
        storage_mm=tuple(storage),
        actual_et_mm=tuple(et_a),
        runoff_mm=tuple(runoff),
        drainage_mm=tuple(drain),
        total_precip_mm=math.fsum(p),
        total_irrigation_mm=math.fsum(irr),
        total_et_mm=math.fsum(et_a),
        total_runoff_mm=math.fsum(runoff),
        total_drainage_mm=math.fsum(drain),
        initial_storage_mm=s0,
        final_storage_mm=s,
        mass_balance_error_mm=err,
        mass_conserved=abs(err) < 1e-10,
    )


# --------------------------------------------------------------------------- Earth-Comp-10 suite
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


def _earth01() -> tuple[bool, str]:
    s0 = isa_atmosphere_profile(0.0)
    s11 = isa_atmosphere_profile(11000.0)
    ok = s0.temperature_k == 288.15 and s0.pressure_pa == 101325.0 and abs(s0.density_kg_m3 - 1.2250) < 1e-4
    ok = ok and abs(s0.speed_of_sound_m_s - 340.294) < 1e-2
    ok = ok and abs(s11.temperature_k - 216.65) < 1e-9 and abs(s11.pressure_pa - 22632.06) < 0.5
    ok = ok and abs(s11.density_kg_m3 - 0.36391) < 1e-4
    return ok, f"rho0={s0.density_kg_m3:.5f} P11={s11.pressure_pa:.2f}"


def _earth02() -> tuple[bool, str]:
    refs = {20000.0: (216.65, 5474.89), 32000.0: (228.65, 868.019), 47000.0: (270.65, 110.906), 51000.0: (270.65, 66.9389)}
    ok = True
    for h, (t, p) in refs.items():
        s = isa_atmosphere_profile(h)
        ok = ok and abs(s.temperature_k - t) < 1e-9 and abs(s.pressure_pa / p - 1.0) < 2e-5
    eps = 1e-6
    for hb in (11000.0, 20000.0, 32000.0, 47000.0):
        lo, hi = isa_atmosphere_profile(hb - eps), isa_atmosphere_profile(hb)
        ok = ok and abs(lo.pressure_pa / hi.pressure_pa - 1.0) < 1e-6 and abs(lo.temperature_k - hi.temperature_k) < 1e-4
    ok = ok and _raises(ValueError, lambda: isa_atmosphere_profile(-1.0)) and _raises(ValueError, lambda: isa_atmosphere_profile(51000.1))
    return ok, "ISA layers continuous, out-of-range fail-closed"


def _earth03() -> tuple[bool, str]:
    e = planetary_radiative_equilibrium()
    mars = planetary_radiative_equilibrium(590.0, 0.25)
    venus = planetary_radiative_equilibrium(2601.0, 0.77)
    ok = abs(e.t_eq_k - (1361.0 * 0.7 / (4.0 * SIGMA_SB)) ** 0.25) < 1e-12 and 254.0 < e.t_eq_k < 255.5
    ok = ok and e.t_surface_k == e.t_eq_k and abs(e.toa_balance_residual_w_m2) < 1e-9
    ok = ok and 205.0 < mars.t_eq_k < 215.0 and 220.0 < venus.t_eq_k < 235.0
    return ok, f"Earth={e.t_eq_k:.2f} Mars={mars.t_eq_k:.2f} Venus={venus.t_eq_k:.2f}"


def _earth04() -> tuple[bool, str]:
    gh = planetary_radiative_equilibrium(greenhouse_emissivity=0.77)
    dbl = co2_radiative_forcing(560.0)
    resp = radiative_forcing_response(dbl)
    ok = 287.0 < gh.t_surface_k < 289.0 and abs(gh.t_surface_k - gh.t_eq_k / (1.0 - 0.385) ** 0.25) < 1e-12
    ok = ok and abs(dbl - 5.35 * math.log(2.0)) < 1e-12 and abs(resp.delta_t_k - 0.8 * dbl) < 1e-12
    ok = ok and co2_radiative_forcing(280.0) == 0.0 and _raises(ValueError, lambda: co2_radiative_forcing(0.0))
    return ok, f"T_surf={gh.t_surface_k:.2f} K, dF(2xCO2)={dbl:.3f}"


def _earth05() -> tuple[bool, str]:
    d = ps_arrival_distance(10.0)
    ok = abs(d - 10.0 / (1.0 / 3.5 - 1.0 / 6.0)) < 1e-12 and abs(d - 84.0) < 1e-9
    ok = ok and ps_arrival_distance(0.0) == 0.0
    ok = ok and _raises(ValueError, lambda: ps_arrival_distance(-1.0)) and _raises(ValueError, lambda: ps_arrival_distance(5.0, 3.0, 3.5))
    return ok, f"d={d:.3f} km"


def _earth06() -> tuple[bool, str]:
    true = np.array([12.0, -7.5])
    sites = [(0.0, 0.0), (50.0, 5.0), (-20.0, 40.0), (30.0, -45.0)]
    st = [(x, y, float(np.hypot(x - true[0], y - true[1]))) for x, y in sites]
    r = trilaterate_epicenter_2d(st)
    ok = abs(r.x_km - true[0]) < 1e-9 and abs(r.y_km - true[1]) < 1e-9 and r.rms_residual_km < 1e-9
    ok = ok and r.station_count == 4 and r.position == (r.x_km, r.y_km)
    return ok, f"epicentre=({r.x_km:.6f}, {r.y_km:.6f})"


def _earth07() -> tuple[bool, str]:
    true = np.array([-15.0, 22.0])
    sites = [(0.0, 0.0), (60.0, 10.0), (-30.0, 50.0), (20.0, -40.0), (-50.0, -20.0)]
    noise = [0.05, -0.04, 0.03, -0.06, 0.02]
    st = [(x, y, float(np.hypot(x - true[0], y - true[1])) + n) for (x, y), n in zip(sites, noise)]
    r = trilaterate_epicenter_2d(st)
    err = float(np.hypot(r.x_km - true[0], r.y_km - true[1]))
    collinear = [(0.0, 0.0, 5.0), (10.0, 0.0, 5.0), (20.0, 0.0, 15.0)]
    ok = err < 0.15 and r.rms_residual_km < 0.1
    ok = ok and _raises(SeismologyError, lambda: trilaterate_epicenter_2d(collinear))
    ok = ok and _raises(SeismologyError, lambda: trilaterate_epicenter_2d(collinear[:2]))
    ok = ok and _raises(SeismologyError, lambda: trilaterate_epicenter_2d([(0, 0, 1), (1, 0, 1), (0, 1, -1)]))
    return ok, f"noisy err={err:.4f} km rms={r.rms_residual_km:.4f}"


def _earth08() -> tuple[bool, str]:
    a = hanks_kanamori_moment_magnitude(1.0e23)
    b = hanks_kanamori_moment_magnitude(seismic_moment_n_m=1.0e16)
    ok = abs(a.mw - ((2.0 / 3.0) * 23.0 - 10.7)) < 1e-12 and abs(a.mw - b.mw) < 1e-12
    ok = ok and abs(hanks_kanamori_moment_magnitude(10.0**25.6).mw - 6.366666666666666) < 1e-9
    ok = ok and _raises(ValueError, lambda: hanks_kanamori_moment_magnitude()) and _raises(
        ValueError, lambda: hanks_kanamori_moment_magnitude(1e20, seismic_moment_n_m=1e13)
    ) and _raises(ValueError, lambda: hanks_kanamori_moment_magnitude(0.0))
    return ok, f"Mw={a.mw:.4f}"


def _earth09() -> tuple[bool, str]:
    r = darcy_groundwater_flux(1e-4, -2.0, 100.0, area_m2=50.0, porosity=0.25)
    ok = abs(r.darcy_flux_m_s - 2e-6) < 1e-18 and r.discharge_m3_s is not None and abs(r.discharge_m3_s - 1e-4) < 1e-16
    ok = ok and r.seepage_velocity_m_s is not None and abs(r.seepage_velocity_m_s - 8e-6) < 1e-17
    ok = ok and _raises(ValueError, lambda: darcy_groundwater_flux(0.0, 1.0, 1.0)) and _raises(ValueError, lambda: darcy_groundwater_flux(1e-4, 1.0, 0.0))
    ok = ok and _raises(ValueError, lambda: darcy_groundwater_flux(1e-4, 1.0, 1.0, porosity=1.5))
    return ok, f"q={r.darcy_flux_m_s:.3e} m/s"


def _earth10() -> tuple[bool, str]:
    rng = np.random.default_rng(20240501)
    precip = list(np.round(rng.gamma(0.6, 9.0, 120), 3))
    for storm_day in (17, 58, 99):  # saturating storms exercise the surface-runoff branch
        precip[storm_day] = 140.0
    pet = list(np.round(3.0 + 2.0 * np.sin(np.arange(120) / 9.0) ** 2, 3))
    irr = [5.0 if i % 15 == 0 else 0.0 for i in range(120)]
    r = simulate_root_zone_water_balance(
        precip, pet, initial_storage_mm=60.0, max_storage_mm=120.0, wilting_point_mm=25.0, irrigation_mm=irr
    )
    ok = r.mass_conserved and abs(r.mass_balance_error_mm) < 1e-10 and r.total_runoff_mm > 0.0
    ok = ok and all(25.0 - 1e-9 <= x <= 120.0 + 1e-9 for x in r.storage_mm[1:]) and r.days == 120
    dry = simulate_root_zone_water_balance([0.0] * 30, [6.0] * 30, initial_storage_mm=40.0, max_storage_mm=100.0, wilting_point_mm=20.0)
    ok = ok and dry.mass_conserved and dry.final_storage_mm >= 20.0 - 1e-9
    ok = ok and _raises(ValueError, lambda: simulate_root_zone_water_balance([1.0], [1.0, 2.0], initial_storage_mm=1.0, max_storage_mm=10.0))
    return ok, f"err={r.mass_balance_error_mm:.2e} mm runoff={r.total_runoff_mm:.1f} mm"


_SUITE: tuple[tuple[str, str, Callable[[], tuple[bool, str]]], ...] = (
    ("EARTH-01", "ISA sea level and tropopause", _earth01),
    ("EARTH-02", "ISA upper layers, continuity and range gate", _earth02),
    ("EARTH-03", "Radiative equilibrium: Earth, Mars, Venus", _earth03),
    ("EARTH-04", "Greenhouse layer, forcing response and CO2 log law", _earth04),
    ("EARTH-05", "P-S arrival distance", _earth05),
    ("EARTH-06", "Exact epicentre trilateration", _earth06),
    ("EARTH-07", "Noisy trilateration and collinear fail-closed", _earth07),
    ("EARTH-08", "Hanks-Kanamori moment magnitude", _earth08),
    ("EARTH-09", "Darcy groundwater flux", _earth09),
    ("EARTH-10", "Root-zone water-balance mass conservation", _earth10),
)


def run_earth_comp_10_suite() -> LabSuiteReport:
    """Run the 10 deterministic Earth-Comp-10 verification tasks."""
    results: list[LabTaskResult] = []
    for task_id, name, fn in _SUITE:
        try:
            ok, detail = fn()
        except Exception as exc:  # a crashing task is a failed task, never a crash
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(LabTaskResult(task_id, name, bool(ok), detail))
    passed = sum(r.passed for r in results)
    return LabSuiteReport("Earth-Comp-10", tuple(results), passed, len(results), passed == len(results), et_now_iso())


# --------------------------------------------------------------------------- horizontal export
_EARTH_ASSETS: tuple[tuple[str, str, str, str], ...] = (
    ("earth_sciences.isa_1976_atmosphere", "ISA-1976 atmosphere profile",
     "Exact ICAO layered barometric model from 0 to 51 km with fail-closed range gate.",
     "earth_comp_10_suite"),
    ("earth_sciences.epicenter_trilateration", "Seismic epicentre trilateration",
     "Linearised seed plus damped Gauss-Newton refinement with collinearity rejection.",
     "seismology_trilateration_residual"),
    ("earth_sciences.root_zone_water_balance", "Root-zone water-balance simulator",
     "Daily bucket model with exact mass-balance residual below 1e-10 mm.",
     "hydrologic_mass_conservation"),
)


def export_earth_sciences_horizontal_assets(
    registry: DomainRegistry | None = None, suite_report: LabSuiteReport | None = None
) -> dict[str, Any]:
    """Publish verified earth-sciences capabilities to ``registry`` or return the payload.

    Fail-closed: a suite that is not 10/10 raises :class:`ValidationGateError`.  Evidence is
    timestamp-free so repeated export is idempotent.
    """
    report = suite_report if suite_report is not None else run_earth_comp_10_suite()
    if report.suite != "Earth-Comp-10" or not report.all_passed or report.passed_count != report.total:
        raise ValidationGateError("Earth-Comp-10 suite must pass fully before horizontal export")
    evidence = {
        "verified": True,
        "experiment_id": "earth-comp-10-v1",
        "verification_receipt": compute_digest([[r.task_id, r.passed] for r in report.results]),
        "evidence_score": report.passed_count / report.total,
        "independent_validation": True,
        "validation_method": "published_standard_atmosphere_values_and_exact_conservation_checks",
        "suite": report.suite,
        "passed_count": report.passed_count,
        "total": report.total,
    }
    digest = compute_digest(evidence)
    published: list[str] = []
    if registry is not None:
        if "earth_sciences" not in registry or not set(EARTH_SCIENCES_LAB_MANIFEST.verification_gates) <= set(
            registry.get("earth_sciences").verification_gates
        ):
            registry.register(copy.deepcopy(EARTH_SCIENCES_LAB_MANIFEST), replace="earth_sciences" in registry)
        for cap_id, title, summary, gate in _EARTH_ASSETS:
            registry.publish_to_horizontal_library(
                "earth_sciences", cap_id, title, summary, evidence, gate, asset_type="verified_capability"
            )
            published.append(cap_id)
    return {
        "domain_id": "earth_sciences",
        "assets": [
            {"capability_id": c, "title": t, "summary": s, "verification_gate": g} for c, t, s, g in _EARTH_ASSETS
        ],
        "published_capability_ids": published,
        "evidence": evidence,
        "evidence_digest": digest,
        "verified": True,
        "generated_at_et": et_now_iso(),
    }
