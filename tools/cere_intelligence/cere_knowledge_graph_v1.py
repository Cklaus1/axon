"""CERE Knowledge Intelligence v1 -- temporal, provenance-tracked knowledge graph.

A pure-stdlib, SQLite-backed store of time-scoped claims with:

* direct structured ingestion of authoritative sources (zero LLM tokens),
* a curated built-in seed corpus with deliberate historical state transitions,
  multi-hop relational chains and explicit contradicted misconceptions,
* a cross-model knowledge diff with a STRICT verification gate: model agreement
  alone never promotes a claim to ``verified``,
* temporal point-in-time queries (``query_at_time``) that never leak
  anachronistic facts, a cycle-safe BFS multi-hop router and a hard-budgeted,
  provenance-tagged, contradiction-aware prompt retriever,
* knowledge compilation: a verified claim can be linked to an executable
  ``CERE-MATH-*`` check after the check passes its test cases.

All timestamps are Eastern Time (``America/New_York``); nothing is emitted in UTC.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import re
import sqlite3
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from zoneinfo import ZoneInfo

__all__ = [
    "ET_ZONE",
    "now_et",
    "VALID_CLAIM_TYPES",
    "VALID_SOURCE_TYPES",
    "VALID_VERIFICATION_STATUSES",
    "AUTHORITATIVE_SOURCE_TOKENS",
    "KnowledgeAsset",
    "TemporalClaim",
    "ContradictionRecord",
    "MultiHopStep",
    "MultiHopPath",
    "TemporalKnowledgeGraph",
    "build_curated_seed_corpus",
    "canonical_claim_key",
    "windows_overlap",
    "is_authoritative_provenance",
]

ET_ZONE = ZoneInfo("America/New_York")

VALID_CLAIM_TYPES = frozenset(
    {"factual", "historical", "scientific", "mathematical", "procedural", "relational", "engineering"}
)
VALID_SOURCE_TYPES = frozenset({"authoritative_direct", "multi_model_synthesis", "compiled_verified"})
VALID_VERIFICATION_STATUSES = frozenset({"pending", "verified", "contradicted", "deprecated"})

AUTHORITATIVE_SOURCE_TOKENS = (
    "wikidata", "rfc", "ieee", "nist", "arxiv", "iso", "ietf", "iau", "bipm", "w3c",
    "ecma", "pep", "gimps", "iupac", "nasa", "cern", "pci-sig", "unicode", "un ", "iana",
)

_ASSET_ID_RE = re.compile(r"^CERE-KNOWLEDGE-(\d{6,})$")
_EXEC_ID_RE = re.compile(r"^CERE-(MATH|KNOWLEDGE)-[0-9A-Za-z][0-9A-Za-z_\-]*$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can did do does for from has have how in is it its of on or "
    "that the their this to was were what when where which who whom why will with".split()
)
_COMPILED_ID_BASE = 100000


def now_et() -> str:
    """Current Eastern Time, ``YYYY-MM-DD HH:MM:SS EST (America/New_York)``."""
    n = datetime.now(ET_ZONE)
    return f"{n.strftime('%Y-%m-%d %H:%M:%S')} {n.tzname()} (America/New_York)"


def is_authoritative_provenance(provenance: str) -> bool:
    low = (provenance or "").lower()
    return any(tok in low for tok in AUTHORITATIVE_SOURCE_TOKENS)


def _norm(s: str) -> str:
    return s.strip().lower()


def canonical_claim_key(
    subject: str, predicate: str, obj: str, valid_from_year: Optional[int],
    valid_to_year: Optional[int], geographic_scope: str = "global",
) -> tuple[str, str, str, Optional[int], Optional[int], str]:
    return (_norm(subject), _norm(predicate), _norm(obj), valid_from_year, valid_to_year,
            _norm(geographic_scope))


def windows_overlap(
    a_from: Optional[int], a_to: Optional[int], b_from: Optional[int], b_to: Optional[int]
) -> Optional[tuple[Optional[int], Optional[int]]]:
    """Inclusive overlap of two ``[from, to]`` windows (``None`` = unbounded).

    Returns ``(start, end)`` (``None`` still meaning unbounded) or ``None`` if disjoint.
    """
    starts = [x for x in (a_from, b_from) if x is not None]
    ends = [x for x in (a_to, b_to) if x is not None]
    start = max(starts) if starts else None
    end = min(ends) if ends else None
    if start is not None and end is not None and start > end:
        return None
    return (start, end)


def _is_year(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# --------------------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------------------
@dataclass
class KnowledgeAsset:
    asset_id: str
    domain: str
    subdomain: str
    claim_type: str
    subject: str
    predicate: str
    object: str
    valid_from_year: Optional[int] = None
    valid_to_year: Optional[int] = None
    geographic_scope: str = "global"
    preconditions: list[str] = field(default_factory=list)
    source_type: str = "authoritative_direct"
    provenance_model_or_uri: str = ""
    checkpoint_revision: str = ""
    verification_status: str = "pending"
    confidence: float = 0.0
    external_sources: list[str] = field(default_factory=list)
    executable_asset_id: Optional[str] = None
    created_at_et: str = field(default_factory=now_et)
    verified_at_et: Optional[str] = None
    priority_for_verification: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.asset_id, str):
            raise ValueError("asset_id must be a string")
        if self.asset_id and not _ASSET_ID_RE.match(self.asset_id):
            raise ValueError(f"asset_id must look like CERE-KNOWLEDGE-NNNNNN, got {self.asset_id!r}")
        for name in ("domain", "subdomain", "subject", "predicate", "object", "geographic_scope"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string")
        for name in ("subject", "predicate", "object", "geographic_scope"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-empty")
        if self.claim_type not in VALID_CLAIM_TYPES:
            raise ValueError(f"invalid claim_type {self.claim_type!r}")
        if self.source_type not in VALID_SOURCE_TYPES:
            raise ValueError(f"invalid source_type {self.source_type!r}")
        if self.verification_status not in VALID_VERIFICATION_STATUSES:
            raise ValueError(f"invalid verification_status {self.verification_status!r}")
        for name in ("valid_from_year", "valid_to_year"):
            v = getattr(self, name)
            if v is not None and not _is_year(v):
                raise ValueError(f"{name} must be an int or None")
        if (self.valid_from_year is not None and self.valid_to_year is not None
                and self.valid_from_year > self.valid_to_year):
            raise ValueError("valid_from_year must be <= valid_to_year")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError("confidence must be a number in [0.0, 1.0]")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("confidence must be within [0.0, 1.0]")
        self.confidence = float(self.confidence)
        if not isinstance(self.preconditions, list) or not isinstance(self.external_sources, list):
            raise ValueError("preconditions and external_sources must be lists")

    def dedup_key(self) -> tuple[str, str, str, Optional[int], Optional[int], str]:
        return canonical_claim_key(self.subject, self.predicate, self.object,
                                   self.valid_from_year, self.valid_to_year, self.geographic_scope)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeAsset":
        if not isinstance(data, dict):
            raise ValueError("claim must be a dict or KnowledgeAsset")
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in data.items() if k in names}
        kw.setdefault("asset_id", "")
        kw.setdefault("domain", "general")
        kw.setdefault("subdomain", "general")
        kw.setdefault("claim_type", "factual")
        for req in ("subject", "predicate", "object"):
            if req not in kw:
                raise ValueError(f"claim is missing required field {req!r}")
        for lst in ("preconditions", "external_sources"):
            if kw.get(lst) is None:
                kw.pop(lst, None)
            elif lst in kw:
                kw[lst] = list(kw[lst])
        return cls(**kw)


TemporalClaim = KnowledgeAsset


@dataclass
class ContradictionRecord:
    contradiction_id: str
    subject: str
    predicate: str
    claim_a_asset_id: str
    claim_b_asset_id: str
    object_a: str
    object_b: str
    overlap_start_year: Optional[int]
    overlap_end_year: Optional[int]
    geographic_scope: str
    donor_models: list[str]
    resolution_status: str
    notes: str
    detected_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class MultiHopStep:
    asset_id: str
    subject: str
    predicate: str
    object: str
    valid_from_year: Optional[int]
    valid_to_year: Optional[int]
    provenance_model_or_uri: str
    verification_status: str = "verified"

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class MultiHopPath:
    start_entity: str
    end_entity: str
    hops: int
    steps: list[MultiHopStep]

    @property
    def entities(self) -> list[str]:
        return [self.start_entity] + [s.object for s in self.steps]

    def to_dict(self) -> dict[str, Any]:
        return {"start_entity": self.start_entity, "end_entity": self.end_entity,
                "hops": self.hops, "steps": [s.to_dict() for s in self.steps]}


# --------------------------------------------------------------------------------------
# Curated seed corpus
# --------------------------------------------------------------------------------------
_AUTH_ROOTS = (
    ("wikidata", "https://www.wikidata.org/"), ("nist", "https://www.nist.gov/"),
    ("ieee", "https://standards.ieee.org/"), ("iso", "https://www.iso.org/"),
    ("bipm", "https://www.bipm.org/"), ("iau", "https://www.iau.org/"),
    ("w3c", "https://www.w3.org/"), ("ietf", "https://www.ietf.org/"),
    ("ecma", "https://ecma-international.org/"), ("pep", "https://peps.python.org/"),
    ("iupac", "https://iupac.org/"), ("nasa", "https://www.nasa.gov/"),
    ("cern", "https://home.cern/"), ("pci-sig", "https://pcisig.com/"),
    ("gimps", "https://www.mersenne.org/"), ("iana", "https://www.iana.org/"),
)


def _external_sources(auth: str) -> list[str]:
    m = re.match(r"^RFC\s*(\d+)", auth)
    if m:
        return [f"https://www.rfc-editor.org/rfc/rfc{m.group(1)}"]
    m = re.match(r"^arXiv:(\S+)", auth)
    if m:
        return [f"https://arxiv.org/abs/{m.group(1)}"]
    low = auth.lower()
    for tok, url in _AUTH_ROOTS:
        if low.startswith(tok):
            return [url]
    return []


def build_curated_seed_corpus() -> list[KnowledgeAsset]:
    """Return the curated, high-precision seed corpus (>= 125 verified/contradicted claims).

    Contains historical state transitions, connected multi-hop relational chains and
    explicit ``contradicted`` misconception records paired with verified truths.
    """
    out: list[KnowledgeAsset] = []
    seen: set[tuple] = set()

    def k(domain: str, sub: str, ctype: str, s: str, p: str, o: str, auth: str,
          vf: Optional[int] = None, vt: Optional[int] = None, *, scope: str = "global",
          conf: float = 0.99, status: str = "verified", pre: Iterable[str] = ()) -> None:
        key = canonical_claim_key(s, p, o, vf, vt, scope)
        if key in seen:  # keep the corpus free of internal duplicates
            return
        seen.add(key)
        out.append(KnowledgeAsset(
            asset_id=f"CERE-KNOWLEDGE-{len(out) + 1:06d}", domain=domain, subdomain=sub,
            claim_type=ctype, subject=s, predicate=p, object=o, valid_from_year=vf,
            valid_to_year=vt, geographic_scope=scope, preconditions=list(pre),
            source_type="authoritative_direct", provenance_model_or_uri=auth,
            checkpoint_revision="curated-seed-v1", verification_status=status, confidence=conf,
            external_sources=_external_sources(auth), created_at_et=now_et(),
            verified_at_et=now_et() if status == "verified" else None,
        ))

    def rel(s: str, p: str, o: str, auth: str, vf: Optional[int] = None, vt: Optional[int] = None,
            domain: str = "computer_science", sub: str = "relations") -> None:
        k(domain, sub, "relational", s, p, o, auth, vf, vt)

    def myth(domain: str, sub: str, s: str, p: str, wrong: str, right: str, auth: str,
             vf: Optional[int] = None) -> None:
        k(domain, sub, "factual", s, p, wrong, auth, vf, None, conf=0.99, status="contradicted")
        k(domain, sub, "factual", s, p, right, auth, vf, None)

    # ---- Astronomy / Pluto / metrology ----------------------------------------------
    k("astronomy", "solar_system", "historical", "Pluto", "classification", "planet", "IAU 1930 discovery / Wikidata", 1930, 2005)
    k("astronomy", "solar_system", "historical", "Pluto", "classification", "dwarf planet", "IAU 2006 Resolution B5", 2006, None)
    k("astronomy", "solar_system", "historical", "Solar System", "number_of_planets", "9", "Wikidata", 1930, 2005)
    k("astronomy", "solar_system", "historical", "Solar System", "number_of_planets", "8", "IAU 2006 Resolution B5", 2006, None)
    k("astronomy", "solar_system", "historical", "Pluto", "discovered_by", "Clyde Tombaugh", "Wikidata", 1930, None)
    k("astronomy", "solar_system", "scientific", "Astronomical unit", "exact_length_meters", "149597870700", "IAU 2012 Resolution B2", 2012, None)
    k("astronomy", "solar_system", "scientific", "Earth", "age_billion_years", "4.54", "Wikidata")
    k("astronomy", "solar_system", "scientific", "Earth", "shape", "oblate spheroid", "NASA")
    k("astronomy", "solar_system", "historical", "Neptune", "discovered_year", "1846", "Wikidata", 1846, None)
    k("physics", "particle", "scientific", "Higgs boson", "discovered_at", "CERN LHC in 2012", "arXiv:1207.7214", 2012, None)
    k("physics", "gravitation", "scientific", "Gravitational waves", "first_direct_detection", "GW150914 by LIGO in 2015", "arXiv:1602.03837", 2016, None)
    k("physics", "relativity", "scientific", "Speed of light in vacuum", "exact_value", "299792458 m/s", "BIPM SI Brochure", 1983, None)
    k("chemistry", "elements", "scientific", "Oganesson", "atomic_number", "118", "IUPAC", 2016, None)
    k("chemistry", "elements", "scientific", "Gold", "atomic_number", "79", "IUPAC")
    k("chemistry", "elements", "scientific", "Carbon", "atomic_number", "6", "IUPAC")
    k("chemistry", "molecules", "scientific", "Water", "chemical_formula", "H2O", "IUPAC")
    k("biology", "genetics", "historical", "DNA double helix", "structure_published", "1953 by Watson and Crick", "Wikidata", 1953, None)
    k("biology", "medicine", "historical", "Penicillin", "discovered_by", "Alexander Fleming in 1928", "Wikidata", 1928, None)

    # SI redefinitions
    k("metrology", "si_units", "historical", "kilogram", "definition", "mass of the International Prototype of the Kilogram", "BIPM 1st CGPM 1889", 1889, 2018)
    k("metrology", "si_units", "historical", "kilogram", "definition", "fixed Planck constant h = 6.62607015e-34 J s", "BIPM SI Brochure 9th edition", 2019, None)
    k("metrology", "si_units", "scientific", "Planck constant", "exact_value", "6.62607015e-34 J s", "BIPM SI Brochure 9th edition", 2019, None)
    k("metrology", "si_units", "historical", "kelvin", "definition", "1/273.16 of the thermodynamic temperature of the triple point of water", "BIPM 13th CGPM 1967", 1954, 2018)
    k("metrology", "si_units", "historical", "kelvin", "definition", "fixed Boltzmann constant k = 1.380649e-23 J/K", "BIPM SI Brochure 9th edition", 2019, None)
    k("metrology", "si_units", "historical", "mole", "definition", "amount of substance with as many entities as atoms in 0.012 kg of carbon-12", "BIPM 14th CGPM 1971", 1971, 2018)
    k("metrology", "si_units", "historical", "mole", "definition", "exactly 6.02214076e23 elementary entities (Avogadro constant)", "BIPM SI Brochure 9th edition", 2019, None)
    k("metrology", "si_units", "historical", "ampere", "definition", "constant current producing 2e-7 N/m force between parallel conductors", "BIPM 9th CGPM 1948", 1948, 2018)
    k("metrology", "si_units", "historical", "ampere", "definition", "fixed elementary charge e = 1.602176634e-19 C", "BIPM SI Brochure 9th edition", 2019, None)
    k("metrology", "si_units", "historical", "metre", "definition", "1650763.73 wavelengths of krypton-86 radiation", "BIPM 11th CGPM 1960", 1960, 1982)
    k("metrology", "si_units", "historical", "metre", "definition", "distance light travels in vacuum in 1/299792458 second", "BIPM 17th CGPM 1983", 1983, None)
    k("metrology", "si_units", "scientific", "second", "definition", "9192631770 periods of caesium-133 hyperfine transition radiation", "BIPM 13th CGPM 1967", 1967, None)

    # ---- Geography / politics (Wikidata) --------------------------------------------
    for c, cap in (("France", "Paris"), ("Japan", "Tokyo"), ("Australia", "Canberra"), ("Canada", "Ottawa"),
                   ("Egypt", "Cairo"), ("Switzerland", "Bern"), ("Italy", "Rome"), ("Spain", "Madrid")):
        k("geography", "capitals", "factual", c, "capital", cap, "Wikidata")
    k("geography", "capitals", "historical", "Brazil", "capital", "Rio de Janeiro", "Wikidata", 1763, 1959)
    k("geography", "capitals", "historical", "Brazil", "capital", "Brasília", "Wikidata", 1960, None)
    k("geography", "capitals", "historical", "Turkey", "capital", "Ankara", "Wikidata", 1923, None)
    k("geography", "capitals", "historical", "Nigeria", "capital", "Lagos", "Wikidata", 1960, 1990)
    k("geography", "capitals", "historical", "Nigeria", "capital", "Abuja", "Wikidata", 1991, None)
    k("geography", "capitals", "historical", "Myanmar", "capital", "Yangon", "Wikidata", 1948, 2005)
    k("geography", "capitals", "historical", "Myanmar", "capital", "Naypyidaw", "Wikidata", 2006, None)
    k("geography", "capitals", "historical", "Kazakhstan", "capital", "Almaty", "Wikidata", 1929, 1996)
    k("geography", "capitals", "historical", "Kazakhstan", "capital", "Astana", "Wikidata", 1997, 2018)
    k("geography", "capitals", "historical", "Kazakhstan", "capital", "Nur-Sultan", "Wikidata", 2019, 2021)
    k("geography", "capitals", "historical", "Kazakhstan", "capital", "Astana", "Wikidata", 2022, None)
    k("geography", "names", "historical", "Istanbul", "internationally_used_name", "Constantinople", "Wikidata", 330, 1929)
    k("geography", "names", "historical", "Istanbul", "internationally_used_name", "Istanbul", "Wikidata", 1930, None)
    k("geography", "names", "historical", "Mumbai", "official_name", "Bombay", "Wikidata", 1700, 1994)
    k("geography", "names", "historical", "Mumbai", "official_name", "Mumbai", "Wikidata", 1995, None)
    k("geography", "names", "historical", "Eswatini", "official_name", "Swaziland", "Wikidata", 1968, 2017)
    k("geography", "names", "historical", "Eswatini", "official_name", "Eswatini", "Wikidata", 2018, None)
    k("geography", "names", "historical", "Sri Lanka", "official_name", "Ceylon", "Wikidata", 1948, 1971)
    k("geography", "names", "historical", "Sri Lanka", "official_name", "Sri Lanka", "Wikidata", 1972, None)
    k("geography", "names", "historical", "Ho Chi Minh City", "former_name", "Saigon (renamed 1976)", "Wikidata", 1976, None)
    k("geography", "physical", "scientific", "Mount Everest", "height_metres", "8848", "Wikidata", 1955, 2019)
    k("geography", "physical", "scientific", "Mount Everest", "height_metres", "8848.86", "Wikidata", 2020, None)
    k("history", "states", "historical", "Soviet Union", "status", "existing union state", "Wikidata", 1922, 1991)
    k("history", "states", "historical", "Soviet Union", "capital", "Moscow", "Wikidata", 1922, 1991)
    k("history", "states", "historical", "Czechoslovakia", "status", "existing federal state", "Wikidata", 1918, 1992)
    k("history", "states", "historical", "East Germany", "status", "existing state (GDR)", "Wikidata", 1949, 1990)
    k("history", "states", "historical", "West Germany", "status", "existing state (FRG)", "Wikidata", 1949, 1990)
    k("history", "states", "historical", "West Germany", "capital", "Bonn", "Wikidata", 1949, 1990)
    k("history", "states", "historical", "East Germany", "capital", "East Berlin", "Wikidata", 1949, 1990)
    k("history", "states", "historical", "Germany", "political_form", "two states: FRG and GDR", "Wikidata", 1949, 1989)
    k("history", "states", "historical", "Germany", "political_form", "single unified federal republic", "Wikidata", 1990, None)
    k("history", "states", "historical", "Germany", "capital", "Berlin", "Wikidata", 1990, None)
    k("history", "states", "historical", "Germany", "currency", "Deutsche Mark", "Wikidata", 1948, 1998)
    k("history", "states", "historical", "Germany", "currency", "euro", "Wikidata", 1999, None)
    k("history", "states", "historical", "United Kingdom", "eu_membership", "member of the European Communities and European Union", "Wikidata", 1973, 2019)
    k("history", "states", "historical", "United Kingdom", "eu_membership", "not a member (withdrew 31 January 2020)", "Wikidata", 2020, None)
    k("history", "states", "historical", "United States", "number_of_states", "48", "Wikidata", 1912, 1958)
    k("history", "states", "historical", "United States", "number_of_states", "50", "Wikidata", 1960, None)
    k("history", "events", "historical", "Apollo 11", "first_crewed_moon_landing", "1969", "NASA", 1969, None)
    k("history", "events", "historical", "World War II", "ended_in", "1945", "Wikidata", 1945, None)
    k("history", "events", "historical", "Berlin Wall", "fell_in", "1989", "Wikidata", 1989, None)

    # ---- Mathematics ----------------------------------------------------------------
    k("mathematics", "number_theory", "mathematical", "Fermat's Last Theorem", "status", "unproven conjecture", "Wikidata", 1637, 1994)
    k("mathematics", "number_theory", "mathematical", "Fermat's Last Theorem", "status", "proven by Andrew Wiles", "Wikidata", 1995, None)
    k("mathematics", "number_theory", "mathematical", "Four color theorem", "status", "proven (Appel and Haken, 1976)", "Wikidata", 1976, None)
    k("mathematics", "topology", "mathematical", "Poincaré conjecture", "status", "proven by Grigori Perelman", "arXiv:math/0211159", 2003, None)
    k("mathematics", "number_theory", "mathematical", "Riemann hypothesis", "status", "open problem", "Wikidata")
    k("mathematics", "number_theory", "mathematical", "Goldbach conjecture", "status", "open problem", "Wikidata")
    k("mathematics", "number_theory", "mathematical", "Collatz conjecture", "status", "open problem", "Wikidata")
    k("mathematics", "analysis", "mathematical", "Pi", "irrationality", "irrational (Lambert, 1761)", "Wikidata", 1761, None)
    k("mathematics", "analysis", "mathematical", "Pi", "transcendence", "transcendental (Lindemann, 1882)", "Wikidata", 1882, None)
    k("mathematics", "analysis", "mathematical", "Euler's Identity", "formula", "e^(i*pi) + 1 = 0", "Wikidata")
    k("mathematics", "analysis", "mathematical", "Basel problem", "sum_of_reciprocal_squares", "pi^2 / 6", "Wikidata", 1735, None)
    k("mathematics", "number_theory", "mathematical", "Prime numbers", "cardinality", "infinitely many (Euclid)", "Wikidata")
    k("mathematics", "number_theory", "mathematical", "Euclidean algorithm", "computes", "greatest common divisor", "Wikidata")
    k("mathematics", "geometry", "mathematical", "Pythagorean theorem", "statement", "a^2 + b^2 = c^2 for right triangles", "Wikidata")
    k("mathematics", "number_theory", "mathematical", "Largest known prime", "value", "2^74207281 - 1", "GIMPS", 2016, 2017)
    k("mathematics", "number_theory", "mathematical", "Largest known prime", "value", "2^82589933 - 1", "GIMPS", 2018, 2023)
    k("mathematics", "number_theory", "mathematical", "Largest known prime", "value", "2^136279841 - 1", "GIMPS", 2024, None)
    k("mathematics", "algebra", "mathematical", "Fundamental theorem of algebra", "statement", "every non-constant complex polynomial has a complex root", "Wikidata")
    k("mathematics", "algorithms", "procedural", "Dijkstra's algorithm", "requires", "non-negative edge weights", "Wikidata", 1959, None)
    k("mathematics", "algorithms", "procedural", "Bellman-Ford algorithm", "handles", "negative edge weights and detects negative cycles", "Wikidata")
    k("mathematics", "algorithms", "procedural", "Binary search", "requires", "sorted input", "Wikidata")
    k("mathematics", "algorithms", "procedural", "Merge sort", "worst_case_time", "O(n log n)", "Wikidata")
    k("mathematics", "algorithms", "procedural", "Kahn's algorithm", "computes", "topological ordering of a DAG", "Wikidata")

    # ---- Networking / protocol standards (RFC) --------------------------------------
    k("networking", "http", "historical", "HTTP/1.1", "defined_by", "RFC 2616", "RFC 2616", 1999, 2013)
    k("networking", "http", "historical", "HTTP/1.1", "defined_by", "RFC 7230", "RFC 7230", 2014, 2021)
    k("networking", "http", "historical", "HTTP/1.1", "defined_by", "RFC 9110", "RFC 9110", 2022, None)
    k("networking", "http", "historical", "HTTP/2", "defined_by", "RFC 7540", "RFC 7540", 2015, 2021)
    k("networking", "http", "historical", "HTTP/2", "defined_by", "RFC 9113", "RFC 9113", 2022, None)
    k("networking", "http", "engineering", "HTTP/3", "defined_by", "RFC 9114", "RFC 9114", 2022, None)
    k("networking", "http", "engineering", "QUIC", "defined_by", "RFC 9000", "RFC 9000", 2021, None)
    k("networking", "http", "procedural", "HTTP idempotent methods", "are", "GET, HEAD, PUT, DELETE, OPTIONS, TRACE", "RFC 9110", 2022, None)
    k("networking", "tcp", "historical", "TCP", "defined_by", "RFC 793", "RFC 793", 1981, 2021)
    k("networking", "tcp", "historical", "TCP", "defined_by", "RFC 9293", "RFC 9293", 2022, None)
    k("networking", "tcp", "procedural", "TCP", "connection_establishment", "three-way handshake: SYN, SYN-ACK, ACK", "RFC 9293")
    k("networking", "tcp", "engineering", "TCP", "minimum_header_bytes", "20", "RFC 9293")
    k("networking", "udp", "engineering", "UDP", "header_bytes", "8", "RFC 768")
    k("networking", "ip", "engineering", "IPv4", "address_bits", "32", "RFC 791")
    k("networking", "ip", "engineering", "IPv6", "address_bits", "128", "RFC 4291")
    k("networking", "ip", "historical", "IPv6", "defined_by", "RFC 1883", "RFC 1883", 1995, 1997)
    k("networking", "ip", "historical", "IPv6", "defined_by", "RFC 2460", "RFC 2460", 1998, 2016)
    k("networking", "ip", "historical", "IPv6", "defined_by", "RFC 8200", "RFC 8200", 2017, None)
    k("networking", "ip", "historical", "IANA IPv4 free pool", "status", "unallocated /8 blocks available", "IANA", 1981, 2010)
    k("networking", "ip", "historical", "IANA IPv4 free pool", "status", "exhausted (3 February 2011)", "IANA", 2011, None)
    k("networking", "ip", "historical", "ARIN IPv4 free pool", "status", "available", "IANA", 1997, 2014)
    k("networking", "ip", "historical", "ARIN IPv4 free pool", "status", "exhausted (24 September 2015)", "IANA", 2015, None)
    k("networking", "dns", "procedural", "DNS resolution", "procedure", "recursive resolver queries root, then TLD, then authoritative servers", "RFC 1034")
    k("networking", "tls", "historical", "TLS", "primary_deployed_version", "TLS 1.2 (RFC 5246)", "RFC 5246", 2008, 2017)
    k("networking", "tls", "historical", "TLS", "primary_deployed_version", "TLS 1.3 (RFC 8446)", "RFC 8446", 2018, None)
    k("networking", "tls", "historical", "TLS 1.0", "status", "permitted", "RFC 2246", 1999, 2020)
    k("networking", "tls", "historical", "TLS 1.0", "status", "deprecated by RFC 8996", "RFC 8996", 2021, None)
    k("networking", "tls", "procedural", "TLS 1.3", "full_handshake_round_trips", "1-RTT", "RFC 8446", 2018, None)
    k("standards", "text", "historical", "UTF-8", "max_bytes_per_code_point", "6 (RFC 2279)", "RFC 2279", 1998, 2002)
    k("standards", "text", "historical", "UTF-8", "max_bytes_per_code_point", "4 (RFC 3629)", "RFC 3629", 2003, None)
    k("standards", "text", "engineering", "JSON", "text_encoding", "UTF-8 between systems", "RFC 8259", 2017, None)
    k("standards", "text", "engineering", "ISO 8601", "date_format", "YYYY-MM-DD", "ISO 8601")
    k("standards", "identifiers", "historical", "UUID", "defined_by", "RFC 4122", "RFC 4122", 2005, 2023)
    k("standards", "identifiers", "historical", "UUID", "defined_by", "RFC 9562", "RFC 9562", 2024, None)
    k("standards", "identifiers", "engineering", "URI", "defined_by", "RFC 3986", "RFC 3986", 2005, None)
    k("standards", "identifiers", "engineering", "ISO 3166-1", "defines", "country codes", "ISO 3166-1")
    k("standards", "identifiers", "engineering", "ISO 4217", "defines", "currency codes", "ISO 4217")

    # ---- Cryptography / security ----------------------------------------------------
    k("cryptography", "hash", "engineering", "SHA-256", "digest_bits", "256", "NIST FIPS 180-4")
    k("cryptography", "hash", "engineering", "SHA-1", "digest_bits", "160", "NIST FIPS 180-4")
    k("cryptography", "hash", "historical", "SHA-1", "digital_signature_status", "approved (FIPS 180-1)", "NIST FIPS 180-1", 1995, 2010)
    k("cryptography", "hash", "historical", "SHA-1", "digital_signature_status", "deprecated for digital signatures (SP 800-131A)", "NIST SP 800-131A", 2011, None)
    k("cryptography", "hash", "historical", "SHA-3", "standardized_in", "NIST FIPS 202 (2015)", "NIST FIPS 202", 2015, None)
    k("cryptography", "cipher", "engineering", "AES", "block_size_bits", "128", "NIST FIPS 197")
    k("cryptography", "cipher", "historical", "AES", "federal_standard", "adopted as FIPS 197", "NIST FIPS 197", 2001, None)
    k("cryptography", "cipher", "historical", "DES", "federal_standard_status", "approved (FIPS 46)", "NIST FIPS 46-3", 1977, 2004)
    k("cryptography", "cipher", "historical", "DES", "federal_standard_status", "withdrawn (FIPS 46-3)", "NIST FIPS 46-3", 2005, None)
    k("cryptography", "mac", "engineering", "HMAC", "defined_by", "RFC 2104", "RFC 2104")
    k("cryptography", "public_key", "engineering", "Ed25519", "defined_by", "RFC 8032", "RFC 8032", 2017, None)
    k("cryptography", "public_key", "engineering", "RSA", "minimum_modulus_bits", "2048", "NIST SP 800-57", 2013, None)
    k("security", "authentication", "procedural", "NIST SP 800-63B", "minimum_memorized_secret_length", "8 characters", "NIST SP 800-63B", 2017, 2024)
    k("security", "authentication", "procedural", "NIST SP 800-63B", "minimum_memorized_secret_length", "15 characters when single-factor (rev 4)", "NIST SP 800-63B-4", 2025, None)
    k("encoding", "binary", "engineering", "Base64", "defined_by", "RFC 4648", "RFC 4648")
    k("security", "tokens", "engineering", "JWT", "defined_by", "RFC 7519", "RFC 7519", 2015, None)
    k("security", "tokens", "engineering", "OAuth 2.0", "defined_by", "RFC 6749", "RFC 6749", 2012, None)

    # ---- Languages / hardware / engineering -----------------------------------------
    k("software", "python", "historical", "Python 2", "support_status", "supported", "Python PEP 373", 2000, 2019)
    k("software", "python", "historical", "Python 2", "support_status", "end of life (1 January 2020)", "Python PEP 373", 2020, None)
    k("software", "python", "historical", "Python", "created_by", "Guido van Rossum", "Wikidata", 1991, None)
    k("software", "javascript", "historical", "JavaScript", "baseline_ecmascript_edition", "ES5 (ECMA-262 5th edition)", "ECMA-262", 2009, 2014)
    k("software", "javascript", "historical", "JavaScript", "baseline_ecmascript_edition", "ES6 / ES2015 (ECMA-262 6th edition)", "ECMA-262", 2015, None)
    k("software", "languages", "historical", "Rust", "first_stable_release", "1.0 in 2015", "Wikidata", 2015, None)
    k("software", "vcs", "historical", "Git", "created_year", "2005", "Wikidata", 2005, None)
    k("hardware", "floating_point", "historical", "IEEE 754", "current_revision", "IEEE 754-1985", "IEEE 754-1985", 1985, 2007)
    k("hardware", "floating_point", "historical", "IEEE 754", "current_revision", "IEEE 754-2008", "IEEE 754-2008", 2008, 2018)
    k("hardware", "floating_point", "historical", "IEEE 754", "current_revision", "IEEE 754-2019", "IEEE 754-2019", 2019, None)
    k("hardware", "floating_point", "engineering", "IEEE 754 binary64", "fraction_bits", "52", "IEEE 754-2019")
    k("hardware", "floating_point", "engineering", "IEEE 754 binary32", "fraction_bits", "23", "IEEE 754-2019")
    k("hardware", "floating_point", "engineering", "IEEE 754 binary16", "fraction_bits", "10", "IEEE 754-2019")
    k("hardware", "network", "engineering", "Ethernet", "default_mtu_bytes", "1500", "IEEE 802.3")
    k("hardware", "bus", "engineering", "PCIe 4.0", "transfer_rate_per_lane", "16 GT/s", "PCI-SIG")
    k("hardware", "bus", "engineering", "PCIe 5.0", "transfer_rate_per_lane", "32 GT/s", "PCI-SIG")
    k("ml", "papers", "historical", "Transformer", "introduced_in", "arXiv:1706.03762 (2017)", "arXiv:1706.03762", 2017, None)
    k("ml", "papers", "historical", "BERT", "introduced_in", "arXiv:1810.04805 (2018)", "arXiv:1810.04805", 2018, None)
    k("ml", "papers", "historical", "ResNet", "introduced_in", "arXiv:1512.03385 (2015)", "arXiv:1512.03385", 2015, None)
    k("ml", "papers", "historical", "Adam optimizer", "introduced_in", "arXiv:1412.6980 (2014)", "arXiv:1412.6980", 2014, None)
    k("ml", "papers", "historical", "GPT-3", "introduced_in", "arXiv:2005.14165 (2020)", "arXiv:2005.14165", 2020, None)
    k("ml", "papers", "historical", "LoRA", "introduced_in", "arXiv:2106.09685 (2021)", "arXiv:2106.09685", 2021, None)
    k("ml", "papers", "historical", "FlashAttention", "introduced_in", "arXiv:2205.14135 (2022)", "arXiv:2205.14135", 2022, None)

    # ---- Connected multi-hop relational chains --------------------------------------
    rel("TCP", "standardized_by", "IETF", "RFC 9293")
    rel("IETF", "publishes", "RFC 9293", "RFC 9293", 2022, None)
    rel("RFC 9293", "obsoletes", "RFC 793", "RFC 9293", 2022, None)
    rel("TCP", "carried_by", "IP", "RFC 9293")
    rel("IP", "carries", "TCP", "RFC 9293")
    rel("HTTP/3", "runs_over", "QUIC", "RFC 9114", 2022, None)
    rel("QUIC", "runs_over", "UDP", "RFC 9000", 2021, None)
    rel("UDP", "runs_over", "IP", "RFC 768")
    rel("Pluto", "located_in", "Kuiper Belt", "IAU / Wikidata", domain="astronomy")
    rel("Kuiper Belt", "part_of", "Solar System", "IAU / Wikidata", domain="astronomy")
    rel("Solar System", "part_of", "Milky Way", "IAU / Wikidata", domain="astronomy")
    rel("Milky Way", "part_of", "Local Group", "IAU / Wikidata", domain="astronomy")
    rel("Euler's Identity", "discovered_by", "Leonhard Euler", "Wikidata", domain="mathematics")
    rel("Leonhard Euler", "born_in", "Basel", "Wikidata", domain="mathematics")
    rel("Basel", "located_in", "Switzerland", "Wikidata", domain="geography")
    rel("RSA", "relies_on", "Modular Exponentiation", "NIST SP 800-57", domain="cryptography")
    rel("Modular Exponentiation", "relies_on", "Euler's Totient Function", "Wikidata", domain="mathematics")
    rel("Euler's Totient Function", "named_after", "Leonhard Euler", "Wikidata", domain="mathematics")
    rel("Transformer", "uses", "Scaled Dot-Product Attention", "arXiv:1706.03762", 2017, None, "ml")
    rel("Scaled Dot-Product Attention", "applies", "Softmax", "arXiv:1706.03762", 2017, None, "ml")
    rel("BERT", "based_on", "Transformer", "arXiv:1810.04805", 2018, None, "ml")
    rel("GPT-3", "based_on", "Transformer", "arXiv:2005.14165", 2020, None, "ml")
    rel("LoRA", "adapts", "Transformer", "arXiv:2106.09685", 2021, None, "ml")
    rel("TLS 1.3", "derives_keys_with", "HKDF", "RFC 8446", 2018, None, "cryptography")
    rel("HKDF", "built_on", "HMAC", "RFC 5869", 2010, None, "cryptography")
    rel("HMAC", "instantiated_with", "SHA-256", "RFC 2104", domain="cryptography")
    rel("SHA-256", "specified_in", "FIPS 180-4", "NIST FIPS 180-4", domain="cryptography")
    rel("FIPS 180-4", "published_by", "NIST", "NIST FIPS 180-4", domain="cryptography")
    rel("Git", "created_by", "Linus Torvalds", "Wikidata", 2005, None, "software")
    rel("Linus Torvalds", "created", "Linux kernel", "Wikidata", 1991, None, "software")
    rel("Linux kernel", "written_in", "C", "Wikidata", domain="software")
    rel("C", "standardized_by", "ISO/IEC 9899", "ISO/IEC 9899", domain="software")
    rel("Russian Federation", "successor_of", "Soviet Union", "Wikidata", 1992, None, "history")
    rel("Istanbul", "located_in", "Turkey", "Wikidata", domain="geography")

    # ---- Contradicted misconceptions + verified truths ------------------------------
    myth("misconception", "geography", "Great Wall of China", "visible_from_moon_with_naked_eye", "true", "false", "NASA")
    myth("misconception", "biology", "Humans", "brain_usage_fraction", "only 10 percent", "essentially all brain regions are used", "Wikidata")
    myth("misconception", "physics", "Glass", "is_slow_flowing_liquid_at_room_temperature", "true", "false (amorphous solid)", "Wikidata")
    myth("misconception", "networking", "TCP", "connection_model", "connectionless", "connection-oriented", "RFC 9293")
    myth("misconception", "physics", "Lightning", "never_strikes_same_place_twice", "true", "false", "NASA")
    myth("misconception", "astronomy", "Pluto", "classification", "gas giant", "dwarf planet", "IAU 2006 Resolution B5", 2006)
    myth("misconception", "cryptography", "SHA-1", "collision_resistant_for_digital_signatures", "true", "false (practical collision found in 2017)", "NIST SP 800-131A")
    myth("misconception", "physics", "Water boiling point", "independent_of_altitude", "true", "false", "Wikidata")
    myth("misconception", "astronomy", "Earth", "shape", "flat", "oblate spheroid", "NASA")
    myth("misconception", "history", "Napoleon Bonaparte", "height_category", "unusually short", "about average for his era", "Wikidata")
    myth("misconception", "hardware", "IEEE 754 floating-point addition", "is_associative", "true", "false", "IEEE 754-2019")

    return out


# --------------------------------------------------------------------------------------
# Graph store
# --------------------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_assets (
    asset_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    subdomain TEXT NOT NULL,
    claim_type TEXT NOT NULL CHECK (claim_type IN
        ('factual','historical','scientific','mathematical','procedural','relational','engineering')),
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    subject_key TEXT NOT NULL,
    predicate_key TEXT NOT NULL,
    object_key TEXT NOT NULL,
    valid_from_year INTEGER,
    valid_to_year INTEGER,
    geographic_scope TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    preconditions_json TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN
        ('authoritative_direct','multi_model_synthesis','compiled_verified')),
    provenance_model_or_uri TEXT NOT NULL,
    checkpoint_revision TEXT NOT NULL,
    verification_status TEXT NOT NULL CHECK (verification_status IN
        ('pending','verified','contradicted','deprecated')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    external_sources_json TEXT NOT NULL,
    executable_asset_id TEXT,
    created_at_et TEXT NOT NULL,
    verified_at_et TEXT,
    priority_for_verification INTEGER NOT NULL DEFAULT 0,
    dedup_key TEXT NOT NULL UNIQUE,
    search_text TEXT NOT NULL,
    llm_tokens_used INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_ka_subject_predicate ON knowledge_assets(subject_key, predicate_key);
CREATE INDEX IF NOT EXISTS idx_ka_status ON knowledge_assets(verification_status);
CREATE INDEX IF NOT EXISTS idx_ka_dedup ON knowledge_assets(dedup_key);
CREATE TABLE IF NOT EXISTS contradictions (
    contradiction_id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    claim_a_asset_id TEXT NOT NULL REFERENCES knowledge_assets(asset_id),
    claim_b_asset_id TEXT NOT NULL REFERENCES knowledge_assets(asset_id),
    object_a TEXT NOT NULL,
    object_b TEXT NOT NULL,
    overlap_start_year INTEGER,
    overlap_end_year INTEGER,
    geographic_scope TEXT NOT NULL,
    donor_models_json TEXT NOT NULL,
    resolution_status TEXT NOT NULL,
    notes TEXT NOT NULL,
    detected_at_et TEXT NOT NULL,
    UNIQUE (claim_a_asset_id, claim_b_asset_id)
);
CREATE INDEX IF NOT EXISTS idx_contra_a ON contradictions(claim_a_asset_id);
CREATE INDEX IF NOT EXISTS idx_contra_b ON contradictions(claim_b_asset_id);
CREATE TABLE IF NOT EXISTS compiled_executables (
    executable_asset_id TEXT PRIMARY KEY,
    source_asset_id TEXT NOT NULL REFERENCES knowledge_assets(asset_id),
    sha256_digest TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    callable_name TEXT NOT NULL,
    test_case_count INTEGER NOT NULL,
    compiled_at_et TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ce_source ON compiled_executables(source_asset_id);
"""

_ASSET_COLUMNS = (
    "asset_id", "domain", "subdomain", "claim_type", "subject", "predicate", "object",
    "subject_key", "predicate_key", "object_key", "valid_from_year", "valid_to_year",
    "geographic_scope", "scope_key", "preconditions_json", "source_type",
    "provenance_model_or_uri", "checkpoint_revision", "verification_status", "confidence",
    "external_sources_json", "executable_asset_id", "created_at_et", "verified_at_et",
    "priority_for_verification", "dedup_key", "search_text", "llm_tokens_used",
)
_INSERT_SQL = (f"INSERT INTO knowledge_assets ({', '.join(_ASSET_COLUMNS)}) "
               f"VALUES ({', '.join('?' for _ in _ASSET_COLUMNS)})")


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2 and t not in _STOPWORDS]


def _phrase(text: str) -> str:
    return " " + " ".join(_TOKEN_RE.findall(text.lower())) + " "


def _years_label(vf: Optional[int], vt: Optional[int]) -> str:
    if vf is None and vt is None:
        return "any-year"
    if vt is None:
        return f"{vf}+"
    if vf is None:
        return f"<={vt}"
    return f"{vf}" if vf == vt else f"{vf}-{vt}"


def _short_provenance(p: str, limit: int = 28) -> str:
    p = p.strip() or "unknown"
    return p if len(p) <= limit else p[: limit - 3] + "..."


class TemporalKnowledgeGraph:
    """SQLite-backed temporal claim store with provenance, verification gate and routers."""

    def __init__(self, db_path: "str | Path" = ":memory:") -> None:
        self._lock = threading.RLock()
        self._closed = False
        if str(db_path) == ":memory:":
            self.db_path = ":memory:"
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            p = Path(db_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(p)
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(_SCHEMA)

    # -- lifecycle -----------------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> "TemporalKnowledgeGraph":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- helpers -------------------------------------------------------------------
    def _next_seq(self) -> int:
        row = self._conn.execute(
            "SELECT MAX(CAST(SUBSTR(asset_id, 16) AS INTEGER)) AS m FROM knowledge_assets"
        ).fetchone()
        return int(row["m"] or 0) + 1

    @staticmethod
    def _row_to_asset(row: sqlite3.Row) -> KnowledgeAsset:
        return KnowledgeAsset(
            asset_id=row["asset_id"], domain=row["domain"], subdomain=row["subdomain"],
            claim_type=row["claim_type"], subject=row["subject"], predicate=row["predicate"],
            object=row["object"], valid_from_year=row["valid_from_year"],
            valid_to_year=row["valid_to_year"], geographic_scope=row["geographic_scope"],
            preconditions=json.loads(row["preconditions_json"]), source_type=row["source_type"],
            provenance_model_or_uri=row["provenance_model_or_uri"],
            checkpoint_revision=row["checkpoint_revision"],
            verification_status=row["verification_status"], confidence=row["confidence"],
            external_sources=json.loads(row["external_sources_json"]),
            executable_asset_id=row["executable_asset_id"], created_at_et=row["created_at_et"],
            verified_at_et=row["verified_at_et"],
            priority_for_verification=bool(row["priority_for_verification"]),
        )

    @staticmethod
    def _asset_values(a: KnowledgeAsset, llm_tokens: int = 0) -> tuple[Any, ...]:
        return (
            a.asset_id, a.domain, a.subdomain, a.claim_type, a.subject, a.predicate, a.object,
            _norm(a.subject), _norm(a.predicate), _norm(a.object), a.valid_from_year,
            a.valid_to_year, a.geographic_scope, _norm(a.geographic_scope),
            json.dumps(a.preconditions), a.source_type, a.provenance_model_or_uri,
            a.checkpoint_revision, a.verification_status, a.confidence,
            json.dumps(a.external_sources), a.executable_asset_id, a.created_at_et,
            a.verified_at_et, 1 if a.priority_for_verification else 0,
            json.dumps(list(a.dedup_key())),
            f"{_norm(a.subject)} {_norm(a.predicate)} {_norm(a.object)}", llm_tokens,
        )

    def _find_by_key(self, a: KnowledgeAsset) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM knowledge_assets WHERE dedup_key = ?", (json.dumps(list(a.dedup_key())),)
        ).fetchone()

    def _insert(self, a: KnowledgeAsset) -> None:
        a.validate()
        self._conn.execute(_INSERT_SQL, self._asset_values(a))

    # -- ingestion -----------------------------------------------------------------
    def ingest_authoritative_claims(
        self, claims: Iterable["KnowledgeAsset | dict[str, Any]"],
        reassign_conflicting_ids: bool = False,
    ) -> dict[str, Any]:
        """Directly ingest structured authoritative claims (no LLM involved, 0 tokens)."""
        inserted = 0
        dedup = 0
        ids: list[str] = []
        authoritative = 0
        with self._lock, self._conn:
            seq = self._next_seq()
            for raw in claims:
                a = (dataclasses.replace(raw) if isinstance(raw, KnowledgeAsset)
                     else KnowledgeAsset.from_dict(raw))
                a.validate()
                existing = self._find_by_key(a)
                if existing is not None:
                    dedup += 1
                    ids.append(existing["asset_id"])
                    continue
                if a.asset_id:
                    clash = self._conn.execute(
                        "SELECT 1 FROM knowledge_assets WHERE asset_id = ?", (a.asset_id,)
                    ).fetchone()
                    if clash is not None:
                        if not reassign_conflicting_ids:
                            raise ValueError(f"asset_id {a.asset_id} already exists with a different claim")
                        a.asset_id = ""
                if not a.asset_id:
                    a.asset_id = f"CERE-KNOWLEDGE-{seq:06d}"
                    seq += 1
                else:
                    m = _ASSET_ID_RE.match(a.asset_id)
                    if m:
                        seq = max(seq, int(m.group(1)) + 1)
                if is_authoritative_provenance(a.provenance_model_or_uri):
                    authoritative += 1
                self._insert(a)
                inserted += 1
                ids.append(a.asset_id)
            total = self._conn.execute("SELECT COUNT(*) AS c FROM knowledge_assets").fetchone()["c"]
        return {
            "inserted": inserted, "deduplicated": dedup, "total_claims": int(total),
            "asset_ids": ids, "llm_tokens_used": 0, "authoritative_provenance_count": authoritative,
            "ingested_at_et": now_et(),
        }

    def load_curated_seed_corpus(self) -> dict[str, Any]:
        """Ingest the curated corpus and record stored misconception contradictions."""
        report = self.ingest_authoritative_claims(build_curated_seed_corpus(),
                                                  reassign_conflicting_ids=True)
        with self._lock, self._conn:
            bad = self._conn.execute(
                "SELECT * FROM knowledge_assets WHERE verification_status = 'contradicted' "
                "AND source_type = 'authoritative_direct'"
            ).fetchall()
            n = 0
            for b in bad:
                goods = self._conn.execute(
                    "SELECT * FROM knowledge_assets WHERE verification_status = 'verified' "
                    "AND subject_key = ? AND predicate_key = ? AND scope_key = ? AND object_key != ?",
                    (b["subject_key"], b["predicate_key"], b["scope_key"], b["object_key"]),
                ).fetchall()
                for g in goods:
                    ov = windows_overlap(b["valid_from_year"], b["valid_to_year"],
                                         g["valid_from_year"], g["valid_to_year"])
                    if ov is None:
                        continue
                    _rec, inserted_new = self._store_contradiction(
                        b["asset_id"], g["asset_id"], b["subject"], b["predicate"], b["object"],
                        g["object"], ov, b["geographic_scope"], [], "resolved_by_authority",
                        "Documented misconception contradicted by an authoritative verified claim.",
                    )
                    if inserted_new:
                        n += 1
        report["misconception_contradictions_recorded"] = n
        return report

    # -- simple access -------------------------------------------------------------
    def get_asset(self, asset_id: str) -> Optional[KnowledgeAsset]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM knowledge_assets WHERE asset_id = ?", (asset_id,)).fetchone()
        return self._row_to_asset(row) if row else None

    def all_assets(self, verification_status: Optional[str] = None) -> list[KnowledgeAsset]:
        with self._lock:
            if verification_status is None:
                rows = self._conn.execute("SELECT * FROM knowledge_assets ORDER BY asset_id").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM knowledge_assets WHERE verification_status = ? ORDER BY asset_id",
                    (verification_status,)).fetchall()
        return [self._row_to_asset(r) for r in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS c FROM knowledge_assets").fetchone()["c"])

    def list_contradictions(self, resolution_status: Optional[str] = None) -> list[ContradictionRecord]:
        with self._lock:
            if resolution_status is None:
                rows = self._conn.execute("SELECT * FROM contradictions ORDER BY contradiction_id").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM contradictions WHERE resolution_status = ? ORDER BY contradiction_id",
                    (resolution_status,)).fetchall()
        return [self._row_to_contradiction(r) for r in rows]

    @staticmethod
    def _row_to_contradiction(r: sqlite3.Row) -> ContradictionRecord:
        return ContradictionRecord(
            contradiction_id=r["contradiction_id"], subject=r["subject"], predicate=r["predicate"],
            claim_a_asset_id=r["claim_a_asset_id"], claim_b_asset_id=r["claim_b_asset_id"],
            object_a=r["object_a"], object_b=r["object_b"],
            overlap_start_year=r["overlap_start_year"], overlap_end_year=r["overlap_end_year"],
            geographic_scope=r["geographic_scope"], donor_models=json.loads(r["donor_models_json"]),
            resolution_status=r["resolution_status"], notes=r["notes"],
            detected_at_et=r["detected_at_et"],
        )

    def _store_contradiction(
        self, id_a: str, id_b: str, subject: str, predicate: str, obj_a: str, obj_b: str,
        overlap: tuple[Optional[int], Optional[int]], scope: str, donors: list[str],
        resolution: str, notes: str,
    ) -> tuple[ContradictionRecord, bool]:
        """Insert (or update) a contradiction row; returns ``(record, inserted)`` where
        ``inserted`` is True only for a newly created row. Caller must hold the lock and a
        transaction."""
        lo, hi = sorted((id_a, id_b))
        if lo != id_a:
            obj_a, obj_b = obj_b, obj_a
        id_a, id_b = lo, hi
        existing = self._conn.execute(
            "SELECT * FROM contradictions WHERE claim_a_asset_id = ? AND claim_b_asset_id = ?",
            (id_a, id_b)).fetchone()
        if existing is not None:
            merged = sorted(set(json.loads(existing["donor_models_json"])) | set(donors))
            self._conn.execute(
                "UPDATE contradictions SET donor_models_json = ?, resolution_status = ?, notes = ? "
                "WHERE contradiction_id = ?",
                (json.dumps(merged), resolution, notes, existing["contradiction_id"]))
            row = self._conn.execute(
                "SELECT * FROM contradictions WHERE contradiction_id = ?",
                (existing["contradiction_id"],)).fetchone()
            return self._row_to_contradiction(row), False
        n = self._conn.execute(
            "SELECT COUNT(*) AS c FROM contradictions").fetchone()["c"]
        cid = f"CERE-CONTRA-{int(n) + 1:06d}"
        while self._conn.execute("SELECT 1 FROM contradictions WHERE contradiction_id = ?", (cid,)).fetchone():
            n += 1
            cid = f"CERE-CONTRA-{int(n) + 1:06d}"
        rec = ContradictionRecord(
            contradiction_id=cid, subject=subject, predicate=predicate, claim_a_asset_id=id_a,
            claim_b_asset_id=id_b, object_a=obj_a, object_b=obj_b, overlap_start_year=overlap[0],
            overlap_end_year=overlap[1], geographic_scope=scope, donor_models=sorted(set(donors)),
            resolution_status=resolution, notes=notes, detected_at_et=now_et())
        self._conn.execute(
            "INSERT INTO contradictions (contradiction_id, subject, predicate, claim_a_asset_id, "
            "claim_b_asset_id, object_a, object_b, overlap_start_year, overlap_end_year, "
            "geographic_scope, donor_models_json, resolution_status, notes, detected_at_et) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rec.contradiction_id, rec.subject, rec.predicate, rec.claim_a_asset_id,
             rec.claim_b_asset_id, rec.object_a, rec.object_b, rec.overlap_start_year,
             rec.overlap_end_year, rec.geographic_scope, json.dumps(rec.donor_models),
             rec.resolution_status, rec.notes, rec.detected_at_et))
        return rec, True

    # -- cross-model diff & verification gate --------------------------------------
    @staticmethod
    def _coerce_donor_claim(raw: "KnowledgeAsset | dict[str, Any]", model: str) -> KnowledgeAsset:
        a = dataclasses.replace(raw) if isinstance(raw, KnowledgeAsset) else KnowledgeAsset.from_dict(raw)
        # A donor model can never self-certify: everything it says starts unverified.
        a.asset_id = ""
        a.source_type = "multi_model_synthesis"
        a.verification_status = "pending"
        a.verified_at_et = None
        a.priority_for_verification = False
        a.executable_asset_id = None
        a.provenance_model_or_uri = model
        if a.confidence == 0.0:
            a.confidence = 0.5
        a.created_at_et = now_et()
        a.validate()
        return a

    def reconcile_multi_model_claims(
        self,
        donor_claims_by_model: dict[str, list["dict[str, Any] | KnowledgeAsset"]],
        primary_source_verifier: Optional[Callable[[KnowledgeAsset], bool]] = None,
        executable_verifier: Optional[Callable[[KnowledgeAsset], bool]] = None,
    ) -> dict[str, Any]:
        """Diff donor-model claims, store contradictions, and apply the strict verification gate.

        Donor agreement NEVER yields ``verified``; only an independent primary-source or
        executable verifier (that does not conflict with an already verified claim) can.
        """
        if not isinstance(donor_claims_by_model, dict) or len(donor_claims_by_model) < 2:
            raise ValueError("reconcile_multi_model_claims requires claims from at least 2 donor models")

        groups: dict[tuple, dict[str, Any]] = {}
        for model in sorted(donor_claims_by_model):
            for raw in donor_claims_by_model[model] or []:
                a = self._coerce_donor_claim(raw, model)
                g = groups.setdefault(a.dedup_key(), {"asset": a, "models": []})
                g["asset"].confidence = max(g["asset"].confidence, a.confidence)
                if model not in g["models"]:
                    g["models"].append(model)
        for g in groups.values():
            g["asset"].provenance_model_or_uri = "+".join(sorted(g["models"]))
        keys = list(groups)

        verifier_errors: list[dict[str, str]] = []

        def run(fn: Optional[Callable[[KnowledgeAsset], bool]], label: str, a: KnowledgeAsset) -> bool:
            if fn is None:
                return False
            try:
                return fn(dataclasses.replace(a)) is True
            except Exception as exc:  # fail closed
                verifier_errors.append({"verifier": label, "subject": a.subject,
                                        "error": f"{type(exc).__name__}: {exc}"})
                return False

        with self._lock, self._conn:
            # donor <-> donor conflicts
            donor_conflicts: list[tuple[tuple, tuple, tuple]] = []
            partners: dict[tuple, set[tuple]] = {k: set() for k in keys}
            for i, ka in enumerate(keys):
                for kb in keys[i + 1:]:
                    A, B = groups[ka]["asset"], groups[kb]["asset"]
                    if (_norm(A.subject) == _norm(B.subject) and _norm(A.predicate) == _norm(B.predicate)
                            and _norm(A.geographic_scope) == _norm(B.geographic_scope)
                            and _norm(A.object) != _norm(B.object)):
                        ov = windows_overlap(A.valid_from_year, A.valid_to_year,
                                             B.valid_from_year, B.valid_to_year)
                        if ov is not None:
                            donor_conflicts.append((ka, kb, ov))
                            partners[ka].add(kb)
                            partners[kb].add(ka)
            # donor <-> verified DB conflicts
            db_conflicts: dict[tuple, list[tuple[sqlite3.Row, tuple]]] = {}
            for key in keys:
                A = groups[key]["asset"]
                rows = self._conn.execute(
                    "SELECT * FROM knowledge_assets WHERE verification_status = 'verified' "
                    "AND subject_key = ? AND predicate_key = ? AND scope_key = ? AND object_key != ?",
                    (_norm(A.subject), _norm(A.predicate), _norm(A.geographic_scope), _norm(A.object)),
                ).fetchall()
                for r in rows:
                    ov = windows_overlap(A.valid_from_year, A.valid_to_year,
                                         r["valid_from_year"], r["valid_to_year"])
                    if ov is not None:
                        db_conflicts.setdefault(key, []).append((r, ov))

            # independent verification
            passed: dict[tuple, str] = {}
            for key in keys:
                a = groups[key]["asset"]
                if run(primary_source_verifier, "primary_source", a):
                    passed[key] = "primary"
                elif run(executable_verifier, "executable", a):
                    passed[key] = "executable"
            effective = {k for k in passed if k not in db_conflicts}

            decisions: dict[tuple, tuple[str, bool]] = {}
            for key in keys:
                multi = len(groups[key]["models"]) >= 2
                if key in db_conflicts:
                    decisions[key] = ("contradicted", True)
                elif partners[key]:
                    if key in effective and not (partners[key] & effective):
                        decisions[key] = ("verified", False)
                    else:
                        decisions[key] = ("contradicted", True)
                elif key in effective:
                    decisions[key] = ("verified", False)
                else:
                    decisions[key] = ("pending", multi)

            # persist candidates
            seq = self._next_seq()
            ids: dict[tuple, str] = {}
            final_status: dict[tuple, str] = {}
            already_verified: list[str] = []
            for key in keys:
                a = groups[key]["asset"]
                status, prio = decisions[key]
                existing = self._find_by_key(a)
                if existing is not None:
                    ids[key] = existing["asset_id"]
                    cur = existing["verification_status"]
                    if cur in ("verified", "deprecated"):
                        final_status[key] = cur
                        already_verified.append(existing["asset_id"]) if cur == "verified" else None
                        continue
                    if cur == "contradicted" and status != "verified":
                        status = "contradicted"
                        prio = prio or True
                    verified_at = now_et() if status == "verified" else None
                    st = "compiled_verified" if passed.get(key) == "executable" and status == "verified" \
                        else existing["source_type"]
                    self._conn.execute(
                        "UPDATE knowledge_assets SET verification_status = ?, verified_at_et = ?, "
                        "priority_for_verification = ?, source_type = ? WHERE asset_id = ?",
                        (status, verified_at, 1 if prio else 0, st, existing["asset_id"]))
                    final_status[key] = status
                    continue
                a.asset_id = f"CERE-KNOWLEDGE-{seq:06d}"
                seq += 1
                a.verification_status = status
                a.priority_for_verification = prio
                if status == "verified":
                    a.verified_at_et = now_et()
                    if passed.get(key) == "executable":
                        a.source_type = "compiled_verified"
                self._insert(a)
                ids[key] = a.asset_id
                final_status[key] = status

            # persist contradictions
            records: list[ContradictionRecord] = []
            for ka, kb, ov in donor_conflicts:
                A, B = groups[ka]["asset"], groups[kb]["asset"]
                one_sided = (final_status[ka] == "verified") != (final_status[kb] == "verified")
                rec, _new = self._store_contradiction(
                    ids[ka], ids[kb], A.subject, A.predicate, A.object, B.object, ov,
                    A.geographic_scope, groups[ka]["models"] + groups[kb]["models"],
                    "resolved_by_verifier" if one_sided else "open",
                    "Donor models disagree on an overlapping validity window.")
                if rec is not None:
                    records.append(rec)
            for key, lst in db_conflicts.items():
                A = groups[key]["asset"]
                for r, ov in lst:
                    rec, _new = self._store_contradiction(
                        ids[key], r["asset_id"], A.subject, A.predicate, A.object, r["object"], ov,
                        A.geographic_scope, groups[key]["models"], "conflicts_with_verified_claim",
                        "Candidate conflicts with an already verified claim; it cannot be verified.")
                    if rec is not None:
                        records.append(rec)

        consensus_ids = [ids[k] for k in keys if len(groups[k]["models"]) >= 2]
        unique_ids = [ids[k] for k in keys if len(groups[k]["models"]) == 1]
        verified_ids = [ids[k] for k in keys if final_status[k] == "verified" and ids[k] not in already_verified]
        pending_prio = [ids[k] for k in keys
                        if final_status[k] == "pending" and decisions[k][1]]
        contradicted_ids = [ids[k] for k in keys if final_status[k] == "contradicted"]
        return {
            "models": sorted(donor_claims_by_model),
            "consensus_asset_ids": consensus_ids,
            "unique_asset_ids": unique_ids,
            "verified_asset_ids": verified_ids,
            "pending_priority_asset_ids": pending_prio,
            "contradicted_asset_ids": contradicted_ids,
            "already_verified_asset_ids": already_verified,
            "contradictions": records,
            "consensus_count": len(consensus_ids),
            "unique_count": len(unique_ids),
            "verified_count": len(verified_ids),
            "pending_priority_count": len(pending_prio),
            "contradiction_count": len(records),
            "verifier_errors": verifier_errors,
            "llm_tokens_used": 0,
            "reconciled_at_et": now_et(),
        }

    # -- temporal & multi-hop router -----------------------------------------------
    @staticmethod
    def _year_clause(as_of_year: Optional[int]) -> tuple[str, list[Any]]:
        if as_of_year is None:
            return "", []
        if not _is_year(as_of_year):
            raise ValueError("as_of_year must be an int or None")
        return (" AND (valid_from_year IS NULL OR valid_from_year <= ?)"
                " AND (valid_to_year IS NULL OR valid_to_year >= ?)", [as_of_year, as_of_year])

    def query_at_time(self, subject: str, predicate: Optional[str] = None,
                      as_of_year: Optional[int] = None, verified_only: bool = True) -> list[KnowledgeAsset]:
        sql = "SELECT * FROM knowledge_assets WHERE subject_key = ?"
        params: list[Any] = [_norm(subject)]
        if predicate is not None:
            sql += " AND predicate_key = ?"
            params.append(_norm(predicate))
        if verified_only:
            sql += " AND verification_status = 'verified'"
        clause, extra = self._year_clause(as_of_year)
        sql += clause + " ORDER BY COALESCE(valid_from_year, -9999), asset_id"
        params += extra
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_asset(r) for r in rows]

    def multi_hop_chain(
        self, start_entity: str, max_hops: int = 3, as_of_year: Optional[int] = None,
        verified_only: bool = True, max_paths: int = 25,
        relation_types: Iterable[str] = ("relational",),
    ) -> list[MultiHopPath]:
        """Deterministic BFS over relational claims (subject -> object edges).

        Returns simple paths (no node is revisited on a path, so cycles terminate) ordered
        by hop count then asset id, honouring ``as_of_year`` / ``verified_only`` at each hop.
        """
        if not _is_year(max_hops) or max_hops < 1:
            raise ValueError("max_hops must be an integer >= 1")
        if not _is_year(max_paths) or max_paths < 1:
            raise ValueError("max_paths must be an integer >= 1")
        types = tuple(relation_types)
        if not types or any(t not in VALID_CLAIM_TYPES for t in types):
            raise ValueError("relation_types must be a non-empty subset of valid claim types")
        clause, extra = self._year_clause(as_of_year)
        status_sql = " AND verification_status = 'verified'" if verified_only else \
            " AND verification_status IN ('verified','pending')"
        type_sql = f" AND claim_type IN ({','.join('?' for _ in types)})"
        sql = ("SELECT * FROM knowledge_assets WHERE subject_key = ?" + type_sql + status_sql
               + clause + " ORDER BY asset_id")
        cache: dict[str, list[KnowledgeAsset]] = {}

        def edges(node_key: str) -> list[KnowledgeAsset]:
            if node_key not in cache:
                with self._lock:
                    rows = self._conn.execute(sql, [node_key, *types, *extra]).fetchall()
                cache[node_key] = [self._row_to_asset(r) for r in rows]
            return cache[node_key]

        start_key = _norm(start_entity)
        paths: list[MultiHopPath] = []
        queue: deque[tuple[list[str], list[KnowledgeAsset]]] = deque([([start_key], [])])
        while queue and len(paths) < max_paths:
            nodes, steps = queue.popleft()
            if len(steps) >= max_hops:
                continue
            for edge in edges(nodes[-1]):
                nxt = _norm(edge.object)
                if nxt in nodes:  # cycle guard: never revisit a node on the current path
                    continue
                new_steps = steps + [edge]
                paths.append(MultiHopPath(
                    start_entity=start_entity, end_entity=edge.object, hops=len(new_steps),
                    steps=[MultiHopStep(
                        asset_id=e.asset_id, subject=e.subject, predicate=e.predicate, object=e.object,
                        valid_from_year=e.valid_from_year, valid_to_year=e.valid_to_year,
                        provenance_model_or_uri=e.provenance_model_or_uri,
                        verification_status=e.verification_status) for e in new_steps]))
                if len(paths) >= max_paths:
                    break
                queue.append((nodes + [nxt], new_steps))
        return paths

    def retrieve_for_prompt(self, query: str, as_of_year: Optional[int] = None,
                            max_chars: int = 900, verified_only: bool = True) -> str:
        """Compact provenance-tagged, contradiction-aware context; ``len(result) <= max_chars``."""
        if not _is_year(max_chars) or max_chars <= 0 or not isinstance(query, str):
            return ""
        qtokens = _tokens(query)
        if not qtokens:
            return ""
        qset = set(qtokens)
        qphrase = _phrase(query)
        probe = sorted(qset, key=lambda t: (-len(t), t))[:16]
        clause, extra = self._year_clause(as_of_year)
        statuses = ["verified", "contradicted"] + ([] if verified_only else ["pending"])
        sql = (f"SELECT * FROM knowledge_assets WHERE verification_status IN "
               f"({','.join('?' for _ in statuses)}) AND ("
               + " OR ".join("instr(search_text, ?) > 0" for _ in probe) + ")" + clause)
        with self._lock:
            rows = self._conn.execute(sql, [*statuses, *probe, *extra]).fetchall()

        scored: list[tuple[float, str, sqlite3.Row]] = []
        for r in rows:
            st, pt, ot = (set(_tokens(r[c])) for c in ("subject_key", "predicate_key", "object_key"))
            overlap = 2.0 * len(qset & st) + 1.0 * len(qset & pt) + 1.5 * len(qset & ot)
            if overlap <= 0:
                continue
            boost = 0.0
            if _phrase(r["subject_key"]) in qphrase and st:
                boost += 4.0
            if ot and _phrase(r["object_key"]) in qphrase:
                boost += 2.5
            score = (overlap + boost) * (0.5 + 0.5 * float(r["confidence"]))
            if as_of_year is None and r["valid_to_year"] is not None:
                score *= 0.9
            scored.append((score, r["asset_id"], r))
        scored.sort(key=lambda t: (-t[0], t[1]))

        items: list[tuple[float, str]] = []
        shown_bad: set[str] = set()
        top_ids: set[str] = set()
        for score, aid, r in scored:
            if r["verification_status"] == "contradicted":
                if len(shown_bad) >= 4:
                    continue
                shown_bad.add(aid)
                with self._lock:
                    good = self._conn.execute(
                        "SELECT object FROM knowledge_assets WHERE verification_status = 'verified' "
                        "AND subject_key = ? AND predicate_key = ? AND scope_key = ? AND object_key != ? "
                        "ORDER BY asset_id LIMIT 1",
                        (r["subject_key"], r["predicate_key"], r["scope_key"], r["object_key"]),
                    ).fetchone()
                fix = f"; verified: {good['object']}" if good else ""
                items.append((score + 0.5,
                              f"[CONTRADICTION/MISCONCEPTION] {aid}: {r['subject']} {r['predicate']} "
                              f"{r['object']} is contradicted{fix}"))
            else:
                if len(top_ids) >= 12:
                    continue
                top_ids.add(aid)
                tag = f"{aid} | {_short_provenance(r['provenance_model_or_uri'])} | " \
                      f"{_years_label(r['valid_from_year'], r['valid_to_year'])}"
                if r["verification_status"] != "verified":
                    tag += f" | {r['verification_status']}"
                items.append((score, f"[{tag}] {r['subject']} {r['predicate']} {r['object']}"))

        # stored contradiction records involving retrieved claims (e.g. donor disagreements)
        relevant = top_ids | shown_bad
        if relevant:
            ph = ",".join("?" for _ in relevant)
            with self._lock:
                crows = self._conn.execute(
                    f"SELECT * FROM contradictions WHERE (claim_a_asset_id IN ({ph}) "
                    f"OR claim_b_asset_id IN ({ph})) ORDER BY contradiction_id",
                    [*sorted(relevant), *sorted(relevant)]).fetchall()
            for c in crows:
                if c["claim_a_asset_id"] in shown_bad or c["claim_b_asset_id"] in shown_bad:
                    continue
                items.append((1.0, f"[CONTRADICTION] {c['contradiction_id']}: {c['subject']} "
                                   f"{c['predicate']}: '{c['object_a']}' vs '{c['object_b']}' "
                                   f"({c['resolution_status']})"))
        items.sort(key=lambda t: -t[0])  # stable: ties keep insertion order

        out = ""
        for _, line in items:
            cand = line if not out else out + "\n" + line
            if len(cand) <= max_chars:
                out = cand
        if not out and items:
            line = items[0][1]
            out = line if len(line) <= max_chars else (
                line[: max_chars - 3] + "..." if max_chars > 3 else line[:max_chars])
        return out[:max_chars]

    # -- knowledge compilation -----------------------------------------------------
    def compile_claim_to_executable(
        self, asset_id: str, check_fn: Callable[..., bool],
        executable_asset_id: Optional[str] = None,
        test_cases: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Link a VERIFIED claim to an executable check; fails closed on any doubt."""
        if not callable(check_fn):
            raise ValueError("check_fn must be callable")
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM knowledge_assets WHERE asset_id = ?", (asset_id,)).fetchone()
        if row is None:
            raise ValueError(f"claim {asset_id!r} not found")
        if row["verification_status"] != "verified":
            raise ValueError(f"claim {asset_id} is {row['verification_status']!r}, not verified; "
                             "refusing to compile")
        cases = list(test_cases or [])
        for i, tc in enumerate(cases):
            if not isinstance(tc, dict) or "args" not in tc or "expected" not in tc \
                    or not isinstance(tc["args"], dict):
                raise ValueError(f"test case {i} must be a dict with 'args' (dict) and 'expected'")
            try:
                got = check_fn(**tc["args"])
            except Exception as exc:
                raise ValueError(f"test case {i} raised {type(exc).__name__}: {exc}") from exc
            exp = tc["expected"]
            same = (isinstance(got, bool) == isinstance(exp, bool)) and got == exp
            if not same:
                raise ValueError(f"test case {i} failed: expected {exp!r}, got {got!r}")
        if executable_asset_id is not None and not _EXEC_ID_RE.match(executable_asset_id):
            raise ValueError("executable_asset_id must start with CERE-MATH- or CERE-KNOWLEDGE-")
        name = getattr(check_fn, "__qualname__", repr(check_fn))
        try:
            sig = str(inspect.signature(check_fn))
        except (TypeError, ValueError):
            sig = "(...)"
        try:
            body = inspect.getsource(check_fn)
        except (OSError, TypeError):
            code = getattr(check_fn, "__code__", None)
            body = code.co_code.hex() if code is not None else name
        spec = {
            "source_asset_id": asset_id, "subject": row["subject"], "predicate": row["predicate"],
            "object": row["object"], "valid_from_year": row["valid_from_year"],
            "valid_to_year": row["valid_to_year"], "callable": name, "signature": sig,
            "test_cases": cases,
        }
        digest = hashlib.sha256(
            (json.dumps(spec, sort_keys=True, default=repr) + "\n" + body).encode("utf-8")).hexdigest()
        with self._lock, self._conn:
            prior = self._conn.execute(
                "SELECT executable_asset_id FROM compiled_executables WHERE source_asset_id = ? "
                "ORDER BY executable_asset_id LIMIT 1", (asset_id,)).fetchone()
            if executable_asset_id is None:
                if prior is not None:
                    executable_asset_id = prior["executable_asset_id"]
                else:
                    n = self._conn.execute("SELECT COUNT(*) AS c FROM compiled_executables").fetchone()["c"]
                    n = int(n)
                    while True:
                        executable_asset_id = f"CERE-MATH-{_COMPILED_ID_BASE + n + 1:06d}"
                        if not self._conn.execute(
                                "SELECT 1 FROM compiled_executables WHERE executable_asset_id = ?",
                                (executable_asset_id,)).fetchone():
                            break
                        n += 1
            else:
                owner = self._conn.execute(
                    "SELECT source_asset_id FROM compiled_executables WHERE executable_asset_id = ?",
                    (executable_asset_id,)).fetchone()
                if owner is not None and owner["source_asset_id"] != asset_id:
                    raise ValueError(f"{executable_asset_id} is already bound to {owner['source_asset_id']}")
            stamp = now_et()
            self._conn.execute(
                "INSERT OR REPLACE INTO compiled_executables (executable_asset_id, source_asset_id, "
                "sha256_digest, spec_json, callable_name, test_case_count, compiled_at_et) "
                "VALUES (?,?,?,?,?,?,?)",
                (executable_asset_id, asset_id, digest, json.dumps(spec, sort_keys=True, default=repr),
                 name, len(cases), stamp))
            self._conn.execute(
                "UPDATE knowledge_assets SET executable_asset_id = ? WHERE asset_id = ?",
                (executable_asset_id, asset_id))
        return {
            "schema": "cere.capability_asset/v1",
            "asset_id": executable_asset_id,
            "executable_asset_id": executable_asset_id,
            "source_asset_id": asset_id,
            "name": name,
            "signature": sig,
            "sha256_digest": digest,
            "verified": True,
            "test_cases_passed": len(cases),
            "claim": f"{row['subject']} {row['predicate']} {row['object']}",
            "compiled_at_et": stamp,
        }
