"""Chemistry lab: formula parsing, molar mass, exact stoichiometric balancing, thermo-kinetics.

Research and simulation only.  Pure Python ``math`` / ``fractions`` / ``re``; no scipy, no
network, no live execution.  Timestamps are US Eastern Time.  Heavy storage lives on the
UGREEN NAS.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Mapping, Sequence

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

CHEMISTRY_STORAGE_ROOT = "/mnt/nas/Models/cere-intelligence-library/domains/chemistry"

# CODATA 2018 exact / recommended constants.
R_GAS = 8.31446261815324  # J / (mol K)  (= N_A * k_B, both exact in the 2019 SI)
AVOGADRO = 6.02214076e23  # 1 / mol

# --------------------------------------------------------------------------- manifest
CHEMISTRY_LAB_MANIFEST: DomainManifest = DomainManifest(
    domain_id="chemistry",
    parent=None,
    version="1.0.0",
    ontology={
        "concepts": ["molecule", "reaction", "catalyst", "bond", "element", "equilibrium", "rate_law", "crystal_phase"],
        "relations": ["reacts_with", "catalyses", "bonds_to", "conserves_mass_of", "equilibrates_with"],
    },
    shared_capabilities=["numerical_verification", "evidence_tracking", "symbolic_reasoning"],
    specialist_capabilities=[
        "chemical_formula_parser",
        "molar_mass_and_mass_fractions",
        "exact_stoichiometric_balancer",
        "gibbs_equilibrium_vant_hoff",
        "arrhenius_kinetics",
        "buffer_ph",
        "goldschmidt_tolerance_factor",
    ],
    data_sources=[{"name": "iupac_standard_atomic_weights", "kind": "embedded_table", "network": False}],
    math_engines=["rational_rref_nullspace", "recursive_descent_formula_parser", "closed_form_thermodynamics"],
    simulators=["deterministic_reaction_thermo_kinetics"],
    verification_gates=[
        "chem_comp_10_suite",
        "stoichiometric_mass_conservation",
        "thermodynamic_consistency",
    ],
    permissions=DomainPermissions(live_execution=False),
    storage_root=CHEMISTRY_STORAGE_ROOT,
    benchmarks=["Chem-Comp-10"],
).validate()


# --------------------------------------------------------------------------- errors
class FormulaParseError(ValueError):
    """A chemical formula is malformed or references an unknown element (fail-closed)."""


class StoichiometryError(ValueError):
    """An equation cannot be balanced uniquely with positive integer coefficients (fail-closed)."""


# --------------------------------------------------------------------------- atomic weights
# Standard / conventional IUPAC atomic weights.  Elements without a stable isotope carry the
# mass number of their longest-lived isotope.
_WEIGHTS_BY_Z: tuple[tuple[str, float], ...] = (
    ("H", 1.008), ("He", 4.002602), ("Li", 6.94), ("Be", 9.0121831), ("B", 10.81),
    ("C", 12.011), ("N", 14.007), ("O", 15.999), ("F", 18.998403163), ("Ne", 20.1797),
    ("Na", 22.98976928), ("Mg", 24.305), ("Al", 26.9815385), ("Si", 28.085), ("P", 30.973761998),
    ("S", 32.06), ("Cl", 35.45), ("Ar", 39.948), ("K", 39.0983), ("Ca", 40.078),
    ("Sc", 44.955908), ("Ti", 47.867), ("V", 50.9415), ("Cr", 51.9961), ("Mn", 54.938044),
    ("Fe", 55.845), ("Co", 58.933194), ("Ni", 58.6934), ("Cu", 63.546), ("Zn", 65.38),
    ("Ga", 69.723), ("Ge", 72.630), ("As", 74.921595), ("Se", 78.971), ("Br", 79.904),
    ("Kr", 83.798), ("Rb", 85.4678), ("Sr", 87.62), ("Y", 88.90584), ("Zr", 91.224),
    ("Nb", 92.90637), ("Mo", 95.95), ("Tc", 98.0), ("Ru", 101.07), ("Rh", 102.90550),
    ("Pd", 106.42), ("Ag", 107.8682), ("Cd", 112.414), ("In", 114.818), ("Sn", 118.710),
    ("Sb", 121.760), ("Te", 127.60), ("I", 126.90447), ("Xe", 131.293), ("Cs", 132.90545196),
    ("Ba", 137.327), ("La", 138.90547), ("Ce", 140.116), ("Pr", 140.90766), ("Nd", 144.242),
    ("Pm", 145.0), ("Sm", 150.36), ("Eu", 151.964), ("Gd", 157.25), ("Tb", 158.92535),
    ("Dy", 162.500), ("Ho", 164.93033), ("Er", 167.259), ("Tm", 168.93422), ("Yb", 173.045),
    ("Lu", 174.9668), ("Hf", 178.49), ("Ta", 180.94788), ("W", 183.84), ("Re", 186.207),
    ("Os", 190.23), ("Ir", 192.217), ("Pt", 195.084), ("Au", 196.966569), ("Hg", 200.592),
    ("Tl", 204.38), ("Pb", 207.2), ("Bi", 208.98040), ("Po", 209.0), ("At", 210.0),
    ("Rn", 222.0), ("Fr", 223.0), ("Ra", 226.0), ("Ac", 227.0), ("Th", 232.0377),
    ("Pa", 231.03588), ("U", 238.02891), ("Np", 237.0), ("Pu", 244.0), ("Am", 243.0),
    ("Cm", 247.0), ("Bk", 247.0), ("Cf", 251.0), ("Es", 252.0), ("Fm", 257.0),
    ("Md", 258.0), ("No", 259.0), ("Lr", 266.0), ("Rf", 267.0), ("Db", 268.0),
    ("Sg", 269.0), ("Bh", 270.0), ("Hs", 277.0), ("Mt", 278.0), ("Ds", 281.0),
    ("Rg", 282.0), ("Cn", 285.0), ("Nh", 286.0), ("Fl", 289.0), ("Mc", 290.0),
    ("Lv", 293.0), ("Ts", 294.0), ("Og", 294.0),
)
IUPAC_ATOMIC_WEIGHTS: dict[str, float] = dict(_WEIGHTS_BY_Z)
ATOMIC_NUMBERS: dict[str, int] = {sym: z for z, (sym, _) in enumerate(_WEIGHTS_BY_Z, start=1)}
if len(IUPAC_ATOMIC_WEIGHTS) != 118:  # pragma: no cover - import-time table integrity guard
    raise RuntimeError("IUPAC_ATOMIC_WEIGHTS must contain exactly 118 distinct elements")


# --------------------------------------------------------------------------- formula parser
_OPEN_TO_CLOSE = {"(": ")", "[": "]"}
_CLOSERS = frozenset(_OPEN_TO_CLOSE.values())
_HYDRATE_SEPS = frozenset(".·")


class _FormulaParser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def error(self, msg: str) -> FormulaParseError:
        return FormulaParseError(f"{msg} at position {self.pos} in {self.text!r}")

    def peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def read_count(self, default: int = 1) -> int:
        start = self.pos
        while self.peek().isascii() and self.peek().isdigit():
            self.pos += 1
        if start == self.pos:
            return default
        digits = self.text[start : self.pos]
        value = int(digits)
        if value <= 0 or digits[0] == "0":
            raise FormulaParseError(f"invalid count {digits!r} in {self.text!r}")
        return value

    def parse_formula(self) -> dict[str, int]:
        total: dict[str, int] = {}
        while True:
            mult = self.read_count()
            part = self.parse_sequence(closer=None)
            if not part:
                raise self.error("empty formula component")
            for el, n in part.items():
                total[el] = total.get(el, 0) + mult * n
            if self.peek() in _HYDRATE_SEPS and self.peek() != "":
                self.pos += 1
                continue
            break
        if self.pos != len(self.text):
            raise self.error(f"unexpected character {self.peek()!r}")
        return total

    def parse_sequence(self, closer: str | None) -> dict[str, int]:
        out: dict[str, int] = {}
        while self.pos < len(self.text):
            ch = self.peek()
            if ch in _OPEN_TO_CLOSE:
                self.pos += 1
                inner = self.parse_sequence(_OPEN_TO_CLOSE[ch])
                if self.peek() != _OPEN_TO_CLOSE[ch]:
                    raise self.error(f"unmatched {ch!r}")
                self.pos += 1
                if not inner:
                    raise self.error("empty group")
                mult = self.read_count()
                for el, n in inner.items():
                    out[el] = out.get(el, 0) + n * mult
            elif ch in _CLOSERS:
                if closer is None or ch != closer:
                    raise self.error(f"unmatched {ch!r}")
                return out
            elif ch.isascii() and ch.isupper():
                start = self.pos
                self.pos += 1
                if self.peek().isascii() and self.peek().islower():
                    self.pos += 1
                symbol = self.text[start : self.pos]
                if symbol not in IUPAC_ATOMIC_WEIGHTS:
                    # a two-letter token may really be a one-letter element + junk
                    raise FormulaParseError(f"unknown element {symbol!r} in {self.text!r}")
                out[symbol] = out.get(symbol, 0) + self.read_count()
            elif ch in _HYDRATE_SEPS:
                if closer is not None:
                    raise self.error("hydrate separator inside a bracket group")
                return out
            else:
                raise self.error(f"unexpected character {ch!r}")
        if closer is not None:
            raise self.error(f"unmatched {_closer_opener(closer)!r}")
        return out


def _closer_opener(closer: str) -> str:
    return next(o for o, c in _OPEN_TO_CLOSE.items() if c == closer)


def parse_chemical_formula(formula: str) -> dict[str, int]:
    """Parse a formula into ``{element: count}`` (nested ``()``/``[]``, hydrates ``.``/``·``)."""
    if not isinstance(formula, str):
        raise FormulaParseError(f"formula must be a string, got {type(formula).__name__}")
    text = formula.strip()
    if not text:
        raise FormulaParseError("empty formula")
    return _FormulaParser(text).parse_formula()


@dataclass(frozen=True)
class MolarMassResult:
    formula: str
    composition: dict[str, int]
    molar_mass_g_mol: float
    mass_fractions: dict[str, float]


def compute_molar_mass(formula: str) -> MolarMassResult:
    comp = parse_chemical_formula(formula)
    parts = {el: IUPAC_ATOMIC_WEIGHTS[el] * n for el, n in comp.items()}
    total = math.fsum(parts.values())
    fractions = {el: m / total for el, m in parts.items()}
    return MolarMassResult(formula.strip(), comp, total, fractions)


# --------------------------------------------------------------------------- stoichiometry
@dataclass(frozen=True)
class BalancedEquationResult:
    equation: str
    reactants: tuple[tuple[int, str], ...]
    products: tuple[tuple[int, str], ...]
    balanced_equation: str
    elements_conserved: bool
    mass_reactants_g_mol: float
    mass_products_g_mol: float


_ARROW_RE = re.compile(r"<?[-=]+>|→|=")


def _split_equation(equation: str) -> tuple[list[str], list[str]]:
    if not isinstance(equation, str) or not equation.strip():
        raise StoichiometryError("equation must be a non-empty string")
    sides = _ARROW_RE.split(equation)
    if len(sides) != 2:
        raise StoichiometryError(f"equation needs exactly one of '->', '=>', '=' : {equation!r}")
    out: list[list[str]] = []
    for side in sides:
        species = [s.strip().replace(" ", "") for s in side.split("+")]
        if not side.strip() or any(not s for s in species):
            raise StoichiometryError(f"empty species in equation {equation!r}")
        for s in species:
            if s[0].isdigit():
                raise StoichiometryError(f"species {s!r} must not carry a leading coefficient")
        out.append(species)
    return out[0], out[1]


def _rref(matrix: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    m = [row[:] for row in matrix]
    rows, cols = len(m), len(m[0])
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        pivot = next((i for i in range(r, rows) if m[i][c] != 0), None)
        if pivot is None:
            continue
        m[r], m[pivot] = m[pivot], m[r]
        lead = m[r][c]
        m[r] = [x / lead for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                factor = m[i][c]
                m[i] = [a - factor * b for a, b in zip(m[i], m[r])]
        pivots.append(c)
        r += 1
    return m, pivots


def _nullspace(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    cols = len(matrix[0])
    rref, pivots = _rref(matrix)
    free = [c for c in range(cols) if c not in pivots]
    basis: list[list[Fraction]] = []
    for f in free:
        vec = [Fraction(0)] * cols
        vec[f] = Fraction(1)
        for row_idx, p in enumerate(pivots):
            vec[p] = -rref[row_idx][f]
        basis.append(vec)
    return basis


def _fmt_side(terms: Sequence[tuple[int, str]]) -> str:
    return " + ".join(f"{n if n != 1 else ''}{sp}" for n, sp in terms)


def balance_chemical_equation(equation: str) -> BalancedEquationResult:
    """Balance with exact rational RREF null-space; fail closed unless the answer is unique."""
    left, right = _split_equation(equation)
    species = left + right
    try:
        comps = [parse_chemical_formula(s) for s in species]
    except FormulaParseError as exc:
        raise StoichiometryError(f"invalid species: {exc}") from exc
    left_elements = set().union(*(comps[i] for i in range(len(left))))
    right_elements = set().union(*(comps[i] for i in range(len(left), len(species))))
    if left_elements != right_elements:
        raise StoichiometryError(
            f"elements differ between sides: reactants-only {sorted(left_elements - right_elements)}, "
            f"products-only {sorted(right_elements - left_elements)}"
        )
    elements = sorted(left_elements)
    matrix = [
        [Fraction(comps[j].get(el, 0)) * (1 if j < len(left) else -1) for j in range(len(species))]
        for el in elements
    ]
    basis = _nullspace(matrix)
    if len(basis) == 0:
        raise StoichiometryError("equation cannot be balanced (null space is empty)")
    if len(basis) > 1:
        raise StoichiometryError(f"equation is underdetermined (nullity {len(basis)}: independent reactions)")
    vec = basis[0]
    lcm = 1
    for x in vec:
        lcm = lcm * x.denominator // math.gcd(lcm, x.denominator)
    ints = [int(x * lcm) for x in vec]
    g = 0
    for n in ints:
        g = math.gcd(g, abs(n))
    ints = [n // g for n in ints]
    if all(n <= 0 for n in ints):
        ints = [-n for n in ints]
    if any(n <= 0 for n in ints):
        raise StoichiometryError(f"no all-positive integer coefficients exist: {ints}")
    reactants = tuple(zip(ints[: len(left)], left))
    products = tuple(zip(ints[len(left) :], right))

    def side_counts(terms: Sequence[tuple[int, str]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for n, sp in terms:
            for el, k in parse_chemical_formula(sp).items():
                counts[el] = counts.get(el, 0) + n * k
        return counts

    r_counts, p_counts = side_counts(reactants), side_counts(products)
    if r_counts != p_counts:  # pragma: no cover - guarded by the exact null space
        raise StoichiometryError("internal error: element conservation failed")
    mass_r = math.fsum(n * compute_molar_mass(sp).molar_mass_g_mol for n, sp in reactants)
    mass_p = math.fsum(n * compute_molar_mass(sp).molar_mass_g_mol for n, sp in products)
    return BalancedEquationResult(
        equation=equation,
        reactants=reactants,
        products=products,
        balanced_equation=f"{_fmt_side(reactants)} -> {_fmt_side(products)}",
        elements_conserved=True,
        mass_reactants_g_mol=mass_r,
        mass_products_g_mol=mass_p,
    )


# --------------------------------------------------------------------------- thermo / kinetics
def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _positive(name: str, value: Any) -> float:
    v = _finite(name, value)
    if v <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return v


def _safe_exp(x: float) -> float:
    """exp(x) that saturates to inf / 0.0 instead of raising OverflowError."""
    if x > 709.782712893384:
        return math.inf
    if x < -745.0:
        return 0.0
    return math.exp(x)


@dataclass(frozen=True)
class GibbsResult:
    delta_h_j_mol: float
    delta_s_j_mol_k: float
    temperature_k: float
    delta_g_j_mol: float
    ln_k: float
    equilibrium_constant: float
    spontaneous: bool


def gibbs_free_energy(delta_h_j_mol: float, delta_s_j_mol_k: float, temperature_k: float) -> GibbsResult:
    dh = _finite("delta_h_j_mol", delta_h_j_mol)
    ds = _finite("delta_s_j_mol_k", delta_s_j_mol_k)
    t = _positive("temperature_k", temperature_k)
    dg = dh - t * ds
    ln_k = -dg / (R_GAS * t)
    return GibbsResult(dh, ds, t, dg, ln_k, _safe_exp(ln_k), dg < 0.0)


def equilibrium_constant(delta_g_j_mol: float, temperature_k: float) -> float:
    """``K = exp(-dG / (R T))`` (saturates to ``inf`` / ``0.0`` beyond float range)."""
    dg = _finite("delta_g_j_mol", delta_g_j_mol)
    t = _positive("temperature_k", temperature_k)
    return _safe_exp(-dg / (R_GAS * t))


@dataclass(frozen=True)
class VanTHoffResult:
    k1: float
    t1_k: float
    t2_k: float
    delta_h_j_mol: float
    ln_k_ratio: float
    k2: float


def vant_hoff_equilibrium(k1: float, t1_k: float, t2_k: float, delta_h_j_mol: float) -> VanTHoffResult:
    """``ln(K2/K1) = -(dH/R) (1/T2 - 1/T1)`` (dH assumed temperature independent)."""
    k1f = _positive("k1", k1)
    t1 = _positive("t1_k", t1_k)
    t2 = _positive("t2_k", t2_k)
    dh = _finite("delta_h_j_mol", delta_h_j_mol)
    ln_ratio = -(dh / R_GAS) * (1.0 / t2 - 1.0 / t1)
    return VanTHoffResult(k1f, t1, t2, dh, ln_ratio, k1f * _safe_exp(ln_ratio))


@dataclass(frozen=True)
class ArrheniusResult:
    pre_exponential_a: float
    activation_energy_j_mol: float
    temperature_k: float
    rate_constant: float
    ln_k: float


def arrhenius_rate_constant(pre_exponential_a: float, activation_energy_j_mol: float, temperature_k: float) -> ArrheniusResult:
    a = _positive("pre_exponential_a", pre_exponential_a)
    ea = _finite("activation_energy_j_mol", activation_energy_j_mol)
    if ea < 0.0:
        raise ValueError("activation_energy_j_mol must be >= 0")
    t = _positive("temperature_k", temperature_k)
    exponent = -ea / (R_GAS * t)
    return ArrheniusResult(a, ea, t, a * _safe_exp(exponent), math.log(a) + exponent)


@dataclass(frozen=True)
class BufferPHResult:
    pka: float
    conj_base_conc: float
    acid_conc: float
    ph: float


def henderson_hasselbalch_ph(pka: float, conj_base_conc: float, acid_conc: float) -> BufferPHResult:
    pk = _finite("pka", pka)
    base = _positive("conj_base_conc", conj_base_conc)
    acid = _positive("acid_conc", acid_conc)
    return BufferPHResult(pk, base, acid, pk + math.log10(base / acid))


@dataclass(frozen=True)
class PerovskiteToleranceResult:
    r_a: float
    r_b: float
    r_o: float
    tolerance_factor: float
    predicted_structure: str


def goldschmidt_tolerance_factor(r_a: float, r_b: float, r_o: float) -> PerovskiteToleranceResult:
    """``t = (rA + rO) / (sqrt(2) (rB + rO))`` with the usual phase windows."""
    a = _positive("r_a", r_a)
    b = _positive("r_b", r_b)
    o = _positive("r_o", r_o)
    t = (a + o) / (math.sqrt(2.0) * (b + o))
    if t < 0.71:
        phase = "non_perovskite"
    elif t < 0.9:
        phase = "orthorhombic_rhombohedral_perovskite"
    elif t <= 1.0:
        phase = "cubic_perovskite"
    else:
        phase = "hexagonal_or_tetragonal"
    return PerovskiteToleranceResult(a, b, o, t, phase)


# --------------------------------------------------------------------------- Chem-Comp-10 suite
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


def _chem01() -> tuple[bool, str]:
    ok = parse_chemical_formula("Fe2(SO4)3") == {"Fe": 2, "S": 3, "O": 12}
    ok = ok and parse_chemical_formula("Ca3(PO4)2") == {"Ca": 3, "P": 2, "O": 8}
    ok = ok and parse_chemical_formula("Mg3(Si2O5)(OH)4") == {"Mg": 3, "Si": 2, "O": 9, "H": 4}
    return ok, "nested parentheses"


def _chem02() -> tuple[bool, str]:
    ok = parse_chemical_formula("CuSO4.5H2O") == {"Cu": 1, "S": 1, "O": 9, "H": 10}
    ok = ok and parse_chemical_formula("K4[Fe(CN)6]·3H2O") == {"K": 4, "Fe": 1, "C": 6, "N": 6, "H": 6, "O": 3}
    return ok, "brackets and hydrates"


def _chem03() -> tuple[bool, str]:
    bad = ["", "Xx2", "Ca(OH", "Ca)OH(", "H0", "H2O)", "H2O$", "(OH)0", "()", "h2o", "H-2"]
    ok = all(_raises(FormulaParseError, lambda f=f: parse_chemical_formula(f)) for f in bad)
    return ok, f"{len(bad)} malformed formulas rejected"


def _chem04() -> tuple[bool, str]:
    water = compute_molar_mass("H2O")
    ok = abs(water.molar_mass_g_mol - (2 * 1.008 + 15.999)) < 1e-12
    for f in ("CuSO4.5H2O", "Ca3(PO4)2", "K4[Fe(CN)6]·3H2O", "C6H12O6"):
        r = compute_molar_mass(f)
        ok = ok and abs(sum(r.mass_fractions.values()) - 1.0) < 1e-12
    return ok, f"M(H2O)={water.molar_mass_g_mol:.3f}"


def _chem05() -> tuple[bool, str]:
    ok = len(IUPAC_ATOMIC_WEIGHTS) == 118 and all(w > 0 for w in IUPAC_ATOMIC_WEIGHTS.values())
    ok = ok and IUPAC_ATOMIC_WEIGHTS["Fe"] == 55.845 and IUPAC_ATOMIC_WEIGHTS["Pb"] == 207.2
    ok = ok and abs(R_GAS - AVOGADRO * 1.380649e-23) < 1e-12
    return ok, "118 elements, R = N_A k_B"


def _chem06() -> tuple[bool, str]:
    cases = {
        "C3H8 + O2 -> CO2 + H2O": "C3H8 + 5O2 -> 3CO2 + 4H2O",
        "KMnO4 + HCl -> KCl + MnCl2 + H2O + Cl2": "2KMnO4 + 16HCl -> 2KCl + 2MnCl2 + 8H2O + 5Cl2",
        "Al + Fe2O3 = Al2O3 + Fe": "2Al + Fe2O3 -> Al2O3 + 2Fe",
        "H3PO4 + Ca(OH)2 => Ca3(PO4)2 + H2O": "2H3PO4 + 3Ca(OH)2 -> Ca3(PO4)2 + 6H2O",
    }
    ok = True
    for eq, want in cases.items():
        r = balance_chemical_equation(eq)
        ok = ok and r.balanced_equation == want and r.elements_conserved
        ok = ok and abs(r.mass_reactants_g_mol - r.mass_products_g_mol) < 1e-9
    return ok, f"{len(cases)} equations balanced exactly"


def _chem07() -> tuple[bool, str]:
    bad = ["H2 + O2 -> H2O + N2", "H2O -> H2O + CO2", "H2 + O2 ->", "H2 + O2", "Fe + O2 -> FeO + Fe2O3",
           "H2 + H2O -> O2", "2H2 + O2 -> 2H2O"]
    ok = all(_raises(StoichiometryError, lambda e=e: balance_chemical_equation(e)) for e in bad)
    return ok, f"{len(bad)} impossible / underdetermined equations rejected"


def _chem08() -> tuple[bool, str]:
    g = gibbs_free_energy(-92_000.0, -198.0, 298.15)
    ok = abs(g.delta_g_j_mol - (-92_000.0 + 298.15 * 198.0)) < 1e-9 and g.spontaneous
    ok = ok and abs(equilibrium_constant(g.delta_g_j_mol, 298.15) / g.equilibrium_constant - 1.0) < 1e-12
    ok = ok and abs(-R_GAS * 298.15 * math.log(g.equilibrium_constant) - g.delta_g_j_mol) < 1e-6
    ok = ok and math.isinf(equilibrium_constant(-1e7, 298.15)) and _raises(ValueError, lambda: equilibrium_constant(0.0, 0.0))
    return ok, f"dG={g.delta_g_j_mol:.1f} J/mol"


def _chem09() -> tuple[bool, str]:
    vh = vant_hoff_equilibrium(1.0e3, 298.15, 350.0, -50_000.0)
    back = vant_hoff_equilibrium(vh.k2, 350.0, 298.15, -50_000.0)
    ok = abs(back.k2 / 1.0e3 - 1.0) < 1e-12 and vh.k2 < 1.0e3
    ar = arrhenius_rate_constant(1.0e13, 75_000.0, 300.0)
    ar2 = arrhenius_rate_constant(1.0e13, 75_000.0, 310.0)
    ok = ok and abs(ar.rate_constant - 1.0e13 * math.exp(-75_000.0 / (R_GAS * 300.0))) < 1e-9 * ar.rate_constant
    ok = ok and ar2.rate_constant > ar.rate_constant
    hh = henderson_hasselbalch_ph(4.76, 0.1, 0.1)
    ok = ok and abs(hh.ph - 4.76) < 1e-12 and abs(henderson_hasselbalch_ph(4.76, 1.0, 0.1).ph - 5.76) < 1e-12
    ok = ok and _raises(ValueError, lambda: arrhenius_rate_constant(-1.0, 1.0, 300.0))
    ok = ok and _raises(ValueError, lambda: henderson_hasselbalch_ph(4.7, 0.0, 0.1))
    return ok, f"vant Hoff k2={vh.k2:.3f}"


def _chem10() -> tuple[bool, str]:
    cubic = goldschmidt_tolerance_factor(1.34, 0.605, 1.40)
    ortho = goldschmidt_tolerance_factor(1.10, 0.65, 1.40)
    tetra = goldschmidt_tolerance_factor(1.61, 0.605, 1.40)
    non = goldschmidt_tolerance_factor(0.80, 0.90, 1.40)
    ok = abs(cubic.tolerance_factor - 2.74 / (math.sqrt(2.0) * 2.005)) < 1e-12
    ok = ok and cubic.predicted_structure == "cubic_perovskite"
    ok = ok and ortho.predicted_structure == "orthorhombic_rhombohedral_perovskite"
    ok = ok and tetra.predicted_structure == "hexagonal_or_tetragonal" and non.predicted_structure == "non_perovskite"
    ok = ok and _raises(ValueError, lambda: goldschmidt_tolerance_factor(0.0, 0.6, 1.4))
    return ok, f"t(cubic)={cubic.tolerance_factor:.4f}"


_SUITE: tuple[tuple[str, str, Callable[[], tuple[bool, str]]], ...] = (
    ("CHEM-01", "Formula parser: nested parentheses", _chem01),
    ("CHEM-02", "Formula parser: brackets and hydrates", _chem02),
    ("CHEM-03", "Formula parser: fail-closed rejection", _chem03),
    ("CHEM-04", "Molar mass and mass fractions sum to 1", _chem04),
    ("CHEM-05", "118-element IUPAC table and CODATA constants", _chem05),
    ("CHEM-06", "Exact rational stoichiometric balancing", _chem06),
    ("CHEM-07", "Balancer fail-closed on impossible / underdetermined", _chem07),
    ("CHEM-08", "Gibbs free energy and equilibrium constant round-trip", _chem08),
    ("CHEM-09", "van 't Hoff, Arrhenius, Henderson-Hasselbalch", _chem09),
    ("CHEM-10", "Goldschmidt tolerance factor phase windows", _chem10),
)


def run_chem_comp_10_suite() -> LabSuiteReport:
    """Run the 10 deterministic Chem-Comp-10 verification tasks."""
    results: list[LabTaskResult] = []
    for task_id, name, fn in _SUITE:
        try:
            ok, detail = fn()
        except Exception as exc:  # a crashing task is a failed task, never a crash
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(LabTaskResult(task_id, name, bool(ok), detail))
    passed = sum(r.passed for r in results)
    return LabSuiteReport("Chem-Comp-10", tuple(results), passed, len(results), passed == len(results), et_now_iso())


# --------------------------------------------------------------------------- horizontal export
_CHEMISTRY_ASSETS: tuple[tuple[str, str, str, str], ...] = (
    ("chemistry.exact_stoichiometric_balancer", "Exact stoichiometric balancer",
     "Rational RREF null-space equation balancer with exact element-conservation proof.",
     "stoichiometric_mass_conservation"),
    ("chemistry.molar_mass_engine", "Formula parser and molar mass engine",
     "Recursive-descent formula parser with 118-element IUPAC molar masses and mass fractions.",
     "chem_comp_10_suite"),
    ("chemistry.thermo_kinetics_toolkit", "Thermodynamics and kinetics toolkit",
     "Gibbs / equilibrium / van 't Hoff / Arrhenius closed forms with round-trip consistency.",
     "thermodynamic_consistency"),
)


def export_chemistry_horizontal_assets(
    registry: DomainRegistry | None = None, suite_report: LabSuiteReport | None = None
) -> dict[str, Any]:
    """Publish verified chemistry capabilities to ``registry`` or return the export payload.

    Fail-closed: a suite that is not 10/10 raises :class:`ValidationGateError`.  Evidence is
    timestamp-free so repeated export is idempotent.
    """
    report = suite_report if suite_report is not None else run_chem_comp_10_suite()
    if report.suite != "Chem-Comp-10" or not report.all_passed or report.passed_count != report.total:
        raise ValidationGateError("Chem-Comp-10 suite must pass fully before horizontal export")
    evidence = {
        "verified": True,
        "experiment_id": "chem-comp-10-v1",
        "verification_receipt": compute_digest([[r.task_id, r.passed] for r in report.results]),
        "evidence_score": report.passed_count / report.total,
        "independent_validation": True,
        "validation_method": "exact_rational_arithmetic_and_closed_form_round_trips",
        "suite": report.suite,
        "passed_count": report.passed_count,
        "total": report.total,
    }
    digest = compute_digest(evidence)
    published: list[str] = []
    if registry is not None:
        if "chemistry" not in registry or not set(CHEMISTRY_LAB_MANIFEST.verification_gates) <= set(
            registry.get("chemistry").verification_gates
        ):
            registry.register(copy.deepcopy(CHEMISTRY_LAB_MANIFEST), replace="chemistry" in registry)
        for cap_id, title, summary, gate in _CHEMISTRY_ASSETS:
            registry.publish_to_horizontal_library(
                "chemistry", cap_id, title, summary, evidence, gate, asset_type="verified_capability"
            )
            published.append(cap_id)
    return {
        "domain_id": "chemistry",
        "assets": [
            {"capability_id": c, "title": t, "summary": s, "verification_gate": g} for c, t, s, g in _CHEMISTRY_ASSETS
        ],
        "published_capability_ids": published,
        "evidence": evidence,
        "evidence_digest": digest,
        "verified": True,
        "generated_at_et": et_now_iso(),
    }
