"""History lab: source corroboration, epistemic partition, chronology/anachronism guard and causal historiography.

Pure stdlib, deterministic. Heavy storage defaults to the UGREEN NAS; nothing is written unless an
explicit save method is called. All timestamps are America/New_York.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence
from zoneinfo import ZoneInfo

# --------------------------------------------------------------------------------------
# Eastern-Time timestamps (the ONLY timezone this module ever emits)
# --------------------------------------------------------------------------------------
ET = ZoneInfo("America/New_York")


def now_et_iso() -> str:
    """ISO-8601 timestamp in America/New_York (offset is -05:00 / -04:00, never UTC)."""
    return datetime.now(ET).isoformat()


def now_et() -> str:
    """Human-readable ET timestamp: ``YYYY-MM-DD HH:MM:SS EST|EDT (America/New_York)``."""
    dt = datetime.now(ET)
    return f"{dt:%Y-%m-%d %H:%M:%S} {dt.tzname()} (America/New_York)"


# --------------------------------------------------------------------------------------
# Self-contained verification-report types (no hard dependency on ``domain_sdk``)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CheckResult:
    check_id: str
    name: str
    passed: bool
    detail: str
    assertions: int
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DomainVerificationReport:
    domain_id: str
    suite_id: str
    checks: tuple[CheckResult, ...]
    generated_at_et: str

    @property
    def total(self) -> int:
        return len(self.checks)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def all_passed(self) -> bool:
        return self.total > 0 and self.passed_count == self.total

    @property
    def summary(self) -> str:
        return f"{self.passed_count}/{self.total}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "suite_id": self.suite_id,
            "passed": self.passed_count,
            "total": self.total,
            "all_passed": self.all_passed,
            "summary": self.summary,
            "generated_at_et": self.generated_at_et,
            "checks": [dataclasses.asdict(c) for c in self.checks],
        }


class _Verdict:
    """Collects real comparisons made inside one check (no hard-coded pass flags)."""

    def __init__(self) -> None:
        self.failures: list[str] = []
        self.n = 0
        self.metrics: dict[str, float] = {}

    def expect(self, cond: bool, msg: str) -> None:
        self.n += 1
        if not cond:
            self.failures.append(msg)

    def close(self, got: float, want: float, tol: float, msg: str, rel: bool = False) -> None:
        err = abs(got - want)
        if rel:
            err /= max(abs(want), 1e-300)
        self.metrics[msg] = float(err)
        self.expect(math.isfinite(got) and err <= tol, f"{msg}: got={got!r} want={want!r} err={err:.3g} tol={tol:g}")

    def raises(self, exc: type, fn: Callable[[], Any], msg: str) -> None:
        try:
            fn()
        except exc:
            self.expect(True, msg)
        except Exception as e:  # wrong exception type
            self.expect(False, f"{msg}: raised {type(e).__name__} instead of {exc.__name__}")
        else:
            self.expect(False, f"{msg}: nothing raised")


def _run_check(check_id: str, name: str, fn: Callable[[_Verdict], None]) -> CheckResult:
    v = _Verdict()
    try:
        fn(v)
    except Exception as e:  # a crashing check is a failing check
        v.failures.append(f"exception {type(e).__name__}: {e}")
    if v.n == 0:
        v.failures.append("check made no assertions")
    passed = not v.failures
    detail = "ok" if passed else "; ".join(v.failures[:5])
    return CheckResult(check_id, name, passed, detail, v.n, dict(v.metrics))


def _canonical_sha256(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _lazy_domain_sdk() -> Any:
    """Import ``domain_sdk`` lazily; ``None`` when the SDK is not (yet) available."""
    try:
        from tools.cere_intelligence.domains import domain_sdk  # type: ignore[attr-defined]
    except ImportError:
        return None
    return domain_sdk


def _try_register_with_sdk(domain_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    sdk = _lazy_domain_sdk()
    if sdk is None:
        return {"status": "domain_sdk_unavailable", "domain_id": domain_id}
    fn = getattr(sdk, "register_domain", None)
    if not callable(fn):
        return {"status": "domain_sdk_has_no_register_domain", "domain_id": domain_id}
    try:
        fn(domain_id, payload)
    except Exception as e:  # SDK API is owned elsewhere; never let it break the export
        return {"status": "domain_sdk_registration_failed", "domain_id": domain_id, "error": type(e).__name__}
    return {"status": "registered", "domain_id": domain_id}


def _finite(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return float(x)


def _nonempty_str(x: Any, name: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return x


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


DOMAIN_ID = "history"
DEFAULT_STORAGE_ROOT = Path("/mnt/nas/Models/cere-intelligence-library/domains/history")

__all__ = [
    "DOMAIN_ID", "DEFAULT_STORAGE_ROOT", "ET", "now_et", "now_et_iso",
    "SOURCE_TYPES", "STANCES", "CLAIM_KINDS", "PRIMARY_TIER", "TIER_WEIGHTS",
    "HistoricalSource", "SourceWeight", "HistoricalClaim", "CorroborationResult", "EpistemicPartition",
    "CorroborationEngine", "PolityRecord", "TreatyRecord", "ValidityCheck", "BorderConflict",
    "AnachronismFinding", "KGSyncReport", "ChronologyValidator", "ChronologicalParadoxError",
    "HistoricalEvent", "CausalEdge", "CausalChain", "CounterfactualAnalysis", "HistoricalCausalGraph",
    "CheckResult", "DomainVerificationReport", "HistoryLab",
]

SOURCE_TYPES = frozenset({"primary", "archival_official", "archaeological", "secondary", "tertiary"})
STANCES = frozenset({"supports", "contradicts", "contextualizes"})
CLAIM_KINDS = frozenset({"factual", "observational", "interpretation"})
PRIMARY_TIER = frozenset({"primary", "archival_official", "archaeological"})
TIER_WEIGHTS = {"primary": 1.0, "archival_official": 0.95, "archaeological": 0.95, "secondary": 0.45, "tertiary": 0.25}
_W_CAP = 0.999999


def _noisy_or(weights: Iterable[float]) -> float:
    """P(at least one independent line of evidence is right) = 1 - prod(1 - w)."""
    prod = 1.0
    for w in weights:
        prod *= 1.0 - min(max(w, 0.0), _W_CAP)
    return 1.0 - prod


# ======================================================================================
# Sources, corroboration, strict epistemic separation
# ======================================================================================
@dataclass(frozen=True)
class HistoricalSource:
    source_id: str
    title: str
    author: str
    source_type: str
    creation_year: int
    event_year: int
    provenance: str
    independence_group: str
    reliability_prior: float = 0.75
    known_bias: float = 0.0
    stance: str = "supports"
    notes: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.source_id, "source_id")
        _nonempty_str(self.independence_group, "independence_group")
        for n in ("title", "author", "provenance", "notes"):
            if not isinstance(getattr(self, n), str):
                raise ValueError(f"{n} must be a string")
        if self.source_type not in SOURCE_TYPES:
            raise ValueError(f"source_type must be one of {sorted(SOURCE_TYPES)}, got {self.source_type!r}")
        if self.stance not in STANCES:
            raise ValueError(f"stance must be one of {sorted(STANCES)}, got {self.stance!r}")
        if not _is_int(self.creation_year) or not _is_int(self.event_year):
            raise ValueError("creation_year and event_year must be ints (BCE negative, CE positive)")
        if not (0.0 <= _finite(self.reliability_prior, "reliability_prior") <= 1.0):
            raise ValueError("reliability_prior must be within [0, 1]")
        if not (-1.0 <= _finite(self.known_bias, "known_bias") <= 1.0):
            raise ValueError("known_bias must be within [-1, 1]")

    @property
    def is_anachronistic(self) -> bool:
        """A source cannot predate the event it describes: that is a provenance defect."""
        return self.creation_year < self.event_year

    @property
    def is_primary_tier(self) -> bool:
        return self.source_type in PRIMARY_TIER


@dataclass(frozen=True)
class SourceWeight:
    source_id: str
    tier_weight: float
    reliability: float
    bias_factor: float
    proximity: float
    base_weight: float
    group_index: int
    independence_discount: float
    effective_weight: float
    anachronistic: bool


@dataclass(frozen=True)
class HistoricalClaim:
    claim_id: str
    statement: str
    claim_kind: str = "factual"
    event_year: Optional[int] = None
    sources: tuple[HistoricalSource, ...] = ()

    def __post_init__(self) -> None:
        _nonempty_str(self.claim_id, "claim_id")
        _nonempty_str(self.statement, "statement")
        if self.claim_kind not in CLAIM_KINDS:
            raise ValueError(f"claim_kind must be one of {sorted(CLAIM_KINDS)}, got {self.claim_kind!r}")
        if self.event_year is not None and not _is_int(self.event_year):
            raise ValueError("event_year must be an int or None")
        object.__setattr__(self, "sources", tuple(self.sources))
        if len({s.source_id for s in self.sources}) != len(self.sources):
            raise ValueError("duplicate source_id within a claim")


CAT_ESTABLISHED = "established_primary_evidence"
CAT_INTERPRETATION = "historiographical_interpretation"
CAT_CONTESTED = "contested_claim"
CAT_INSUFFICIENT = "insufficient_evidence"
_CATEGORIES = (CAT_ESTABLISHED, CAT_INTERPRETATION, CAT_CONTESTED, CAT_INSUFFICIENT)


@dataclass(frozen=True)
class CorroborationResult:
    claim_id: str
    category: str
    support_score: float
    primary_support_score: float
    secondary_support_score: float
    contradiction_score: float
    primary_contradiction_score: float
    independent_primary_groups: int
    weights: tuple[SourceWeight, ...]
    anachronistic_source_ids: tuple[str, ...]
    reasons: tuple[str, ...]
    timestamp_et: str

    @property
    def is_established(self) -> bool:
        return self.category == CAT_ESTABLISHED


@dataclass(frozen=True)
class EpistemicPartition:
    established_primary_evidence: tuple[CorroborationResult, ...]
    historiographical_interpretations: tuple[CorroborationResult, ...]
    contested_claims: tuple[CorroborationResult, ...]
    insufficient_evidence: tuple[CorroborationResult, ...]

    def ids(self) -> dict[str, list[str]]:
        return {
            CAT_ESTABLISHED: [r.claim_id for r in self.established_primary_evidence],
            "historiographical_interpretations": [r.claim_id for r in self.historiographical_interpretations],
            "contested_claims": [r.claim_id for r in self.contested_claims],
            "insufficient_evidence": [r.claim_id for r in self.insufficient_evidence],
        }

    @property
    def total(self) -> int:
        return (len(self.established_primary_evidence) + len(self.historiographical_interpretations)
                + len(self.contested_claims) + len(self.insufficient_evidence))


class CorroborationEngine:
    """Weights sources (tier, bias, reliability, temporal proximity, independence) and assigns every
    claim to exactly one epistemic category. Interpretations are never 'established'."""

    def __init__(self, decay_years: float = 150.0, support_threshold: float = 0.80,
                 contradiction_threshold: float = 0.30, primary_contradiction_threshold: float = 0.25,
                 min_independent_primary: int = 2) -> None:
        if _finite(decay_years, "decay_years") <= 0.0:
            raise ValueError("decay_years must be > 0")
        for n, x in (("support_threshold", support_threshold), ("contradiction_threshold", contradiction_threshold),
                     ("primary_contradiction_threshold", primary_contradiction_threshold)):
            if not (0.0 < _finite(x, n) < 1.0):
                raise ValueError(f"{n} must be in (0, 1)")
        if not _is_int(min_independent_primary) or min_independent_primary < 1:
            raise ValueError("min_independent_primary must be an int >= 1")
        self.decay_years = float(decay_years)
        self.support_threshold = float(support_threshold)
        self.contradiction_threshold = float(contradiction_threshold)
        self.primary_contradiction_threshold = float(primary_contradiction_threshold)
        self.min_independent_primary = min_independent_primary

    # -- weighting ----------------------------------------------------------------
    def temporal_proximity(self, source: HistoricalSource) -> float:
        """exp(-max(0, creation_year - event_year) / decay_years)."""
        return math.exp(-max(0, source.creation_year - source.event_year) / self.decay_years)

    def base_weight(self, source: HistoricalSource) -> float:
        if source.is_anachronistic:
            return 0.0
        bias_factor = 1.0 - 0.6 * abs(source.known_bias)
        return TIER_WEIGHTS[source.source_type] * source.reliability_prior * bias_factor * self.temporal_proximity(source)

    def weigh_sources(self, sources: Sequence[HistoricalSource]) -> dict[str, SourceWeight]:
        """Per-source effective weights. Inside one independence group the strongest source counts
        fully and each further (copied) source gets 1 / (1 + idx): copies never look independent."""
        by_group: dict[str, list[HistoricalSource]] = {}
        for s in sources:
            if not s.is_anachronistic:
                by_group.setdefault(s.independence_group, []).append(s)
        idx: dict[str, int] = {}
        for members in by_group.values():
            for i, s in enumerate(sorted(members, key=lambda m: (-self.base_weight(m), m.source_id))):
                idx[s.source_id] = i
        out: dict[str, SourceWeight] = {}
        for s in sources:
            anach = s.is_anachronistic
            base = self.base_weight(s)
            gi = idx.get(s.source_id, 0)
            disc = 1.0 / (1.0 + gi)
            out[s.source_id] = SourceWeight(
                s.source_id, TIER_WEIGHTS[s.source_type], s.reliability_prior,
                1.0 - 0.6 * abs(s.known_bias), self.temporal_proximity(s), base, gi, disc,
                0.0 if anach else base * disc, anach)
        return out

    # -- classification -----------------------------------------------------------
    def evaluate_claim(self, claim: HistoricalClaim,
                       sources: Optional[Sequence[HistoricalSource]] = None) -> CorroborationResult:
        srcs = tuple(claim.sources if sources is None else sources)
        if len({s.source_id for s in srcs}) != len(srcs):
            raise ValueError("duplicate source_id among sources")
        w = self.weigh_sources(srcs)
        valid = [s for s in srcs if not s.is_anachronistic and w[s.source_id].effective_weight > 0.0]
        sup = [s for s in valid if s.stance == "supports"]
        con = [s for s in valid if s.stance == "contradicts"]
        ew = lambda s: w[s.source_id].effective_weight  # noqa: E731
        support = _noisy_or(ew(s) for s in sup)
        p_support = _noisy_or(ew(s) for s in sup if s.is_primary_tier)
        s_support = _noisy_or(ew(s) for s in sup if not s.is_primary_tier)
        contra = _noisy_or(ew(s) for s in con)
        p_contra = _noisy_or(ew(s) for s in con if s.is_primary_tier)
        groups = len({s.independence_group for s in sup if s.is_primary_tier})
        anach = tuple(sorted(s.source_id for s in srcs if s.is_anachronistic))
        reasons: list[str] = []
        if anach:
            reasons.append(f"anachronistic provenance defect (creation before event), weight 0: {list(anach)}")

        material_contra = contra >= self.contradiction_threshold or p_contra >= self.primary_contradiction_threshold
        if claim.claim_kind == "interpretation":
            cat = CAT_INTERPRETATION
            reasons.append("interpretive thesis: historiography, never promoted to established primary evidence")
            if material_contra:
                reasons.append("interpretation is also materially contradicted by sources")
        elif material_contra:
            cat = CAT_CONTESTED
            reasons.append(f"material contradiction (score={contra:.3f}, primary={p_contra:.3f})")
        elif groups >= self.min_independent_primary and p_support >= self.support_threshold:
            cat = CAT_ESTABLISHED
            reasons.append(f"{groups} independent primary-tier groups, corroboration {p_support:.3f} "
                           f">= {self.support_threshold:.2f}, no strong primary contradiction")
        elif groups == 0 and s_support >= self.support_threshold:
            cat = CAT_INTERPRETATION
            reasons.append("supported only by secondary/tertiary historiography (no primary support)")
        else:
            cat = CAT_INSUFFICIENT
            reasons.append(f"insufficient: {groups} independent primary group(s), primary corroboration "
                           f"{p_support:.3f}, secondary {s_support:.3f}")
        return CorroborationResult(claim.claim_id, cat, support, p_support, s_support, contra, p_contra, groups,
                                   tuple(w[s.source_id] for s in srcs), anach, tuple(reasons), now_et_iso())

    def partition_claims(self, claims: Iterable[HistoricalClaim]) -> EpistemicPartition:
        buckets: dict[str, list[CorroborationResult]] = {c: [] for c in _CATEGORIES}
        seen: set[str] = set()
        for c in claims:
            if c.claim_id in seen:
                raise ValueError(f"duplicate claim_id {c.claim_id!r}")
            seen.add(c.claim_id)
            r = self.evaluate_claim(c)
            buckets[r.category].append(r)
        return EpistemicPartition(tuple(buckets[CAT_ESTABLISHED]), tuple(buckets[CAT_INTERPRETATION]),
                                  tuple(buckets[CAT_CONTESTED]), tuple(buckets[CAT_INSUFFICIENT]))


# ======================================================================================
# Chronology: polities, treaties, borders, anachronisms
# ======================================================================================
@dataclass(frozen=True)
class PolityRecord:
    polity_id: str
    name: str
    start_year: int
    end_year: int
    territory_tags: tuple[str, ...]
    sovereign_territories: tuple[str, ...] = ()
    provenance: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.polity_id, "polity_id")
        _nonempty_str(self.name, "name")
        if not _is_int(self.start_year) or not _is_int(self.end_year):
            raise ValueError("start_year and end_year must be ints (BCE negative, CE positive)")
        if self.start_year > self.end_year:
            raise ValueError(f"start_year {self.start_year} must be <= end_year {self.end_year}")
        tags = tuple(self.territory_tags)
        sov = tuple(self.sovereign_territories)
        for t in tags + sov:
            _nonempty_str(t, "territory tag")
        # sovereignty implies the territory is also among the polity's tags
        object.__setattr__(self, "territory_tags", tags + tuple(t for t in sov if t not in tags))
        object.__setattr__(self, "sovereign_territories", sov)

    def active_at(self, year: int) -> bool:
        return self.start_year <= year <= self.end_year


@dataclass(frozen=True)
class TreatyRecord:
    treaty_id: str
    name: str
    signed_year: int
    end_year: Optional[int]
    signatories: tuple[str, ...]
    territory_tags: tuple[str, ...] = ()
    provenance: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.treaty_id, "treaty_id")
        _nonempty_str(self.name, "name")
        if not _is_int(self.signed_year):
            raise ValueError("signed_year must be an int")
        if self.end_year is not None:
            if not _is_int(self.end_year):
                raise ValueError("end_year must be an int or None (open-ended)")
            if self.end_year < self.signed_year:
                raise ValueError("end_year must be >= signed_year")
        object.__setattr__(self, "signatories", tuple(self.signatories))
        object.__setattr__(self, "territory_tags", tuple(self.territory_tags))
        if len(self.signatories) < 2:
            raise ValueError("a treaty needs at least two signatories")

    def in_force_at(self, year: int) -> bool:
        return self.signed_year <= year and (self.end_year is None or year <= self.end_year)


@dataclass(frozen=True)
class ValidityCheck:
    entity_id: str
    entity_type: str
    year: int
    is_valid: bool
    status: str  # valid | not_yet_existing | no_longer_existing | unknown_entity
    valid_from: Optional[int]
    valid_to: Optional[int]
    years_outside: int
    detail: str


@dataclass(frozen=True)
class BorderConflict:
    territory_tag: str
    year: int
    kind: str  # overlapping_sovereignty | disputed_claim | contested_claims
    polity_ids: tuple[str, ...]
    sovereign_polity_ids: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class AnachronismFinding:
    kind: str
    subject_id: str
    statement_year: int
    severity: str  # error | warning
    detail: str


@dataclass(frozen=True)
class KGSyncReport:
    backend: str  # "knowledge_graph" | "local_fallback"
    prepared: int
    inserted: int
    deduplicated: int
    total_claims: int
    synced_at_et: str


class ChronologyValidator:
    def __init__(self, polities: Iterable[PolityRecord] = (), treaties: Iterable[TreatyRecord] = (),
                 events: Optional[dict[str, int]] = None) -> None:
        self.polities: dict[str, PolityRecord] = {}
        self.treaties: dict[str, TreatyRecord] = {}
        self.events: dict[str, int] = {}
        self._local_claims: list[dict[str, Any]] = []
        for p in polities:
            self.add_polity(p)
        for t in treaties:
            self.add_treaty(t)
        for k, y in (events or {}).items():
            self.add_event_year(k, y)

    def add_polity(self, p: PolityRecord) -> None:
        if p.polity_id in self.polities:
            raise ValueError(f"duplicate polity_id {p.polity_id!r}")
        self.polities[p.polity_id] = p

    def add_treaty(self, t: TreatyRecord) -> None:
        if t.treaty_id in self.treaties:
            raise ValueError(f"duplicate treaty_id {t.treaty_id!r}")
        for s in t.signatories:
            if s not in self.polities:
                raise ValueError(f"treaty {t.treaty_id!r}: unknown signatory polity {s!r}")
        self.treaties[t.treaty_id] = t

    def add_event_year(self, event_id: str, year: int) -> None:
        _nonempty_str(event_id, "event_id")
        if not _is_int(year):
            raise ValueError("event year must be an int")
        self.events[event_id] = year

    @staticmethod
    def _validity(entity_id: str, kind: str, year: int, lo: int, hi: Optional[int]) -> ValidityCheck:
        if not _is_int(year):
            raise ValueError("year must be an int (BCE negative, CE positive)")
        if year < lo:
            return ValidityCheck(entity_id, kind, year, False, "not_yet_existing", lo, hi, lo - year,
                                 f"{kind} {entity_id!r} begins in {lo}, {lo - year} year(s) after {year}")
        if hi is not None and year > hi:
            return ValidityCheck(entity_id, kind, year, False, "no_longer_existing", lo, hi, year - hi,
                                 f"{kind} {entity_id!r} ended in {hi}, {year - hi} year(s) before {year}")
        return ValidityCheck(entity_id, kind, year, True, "valid", lo, hi, 0,
                             f"{kind} {entity_id!r} is valid in {year}")

    def check_polity_validity(self, polity_id: str, year: int) -> ValidityCheck:
        p = self.polities.get(polity_id)
        if p is None:
            return ValidityCheck(polity_id, "polity", year, False, "unknown_entity", None, None, 0,
                                 f"unknown polity {polity_id!r}")
        return self._validity(polity_id, "polity", year, p.start_year, p.end_year)

    def check_treaty_validity(self, treaty_id: str, year: int) -> ValidityCheck:
        t = self.treaties.get(treaty_id)
        if t is None:
            return ValidityCheck(treaty_id, "treaty", year, False, "unknown_entity", None, None, 0,
                                 f"unknown treaty {treaty_id!r}")
        return self._validity(treaty_id, "treaty", year, t.signed_year, t.end_year)

    def check_border_conflicts(self, territory_tag: str, year: int) -> list[BorderConflict]:
        if not _is_int(year):
            raise ValueError("year must be an int")
        active = [p for _, p in sorted(self.polities.items()) if p.active_at(year) and territory_tag in p.territory_tags]
        sovereign = [p for p in active if territory_tag in p.sovereign_territories]
        others = [p for p in active if territory_tag not in p.sovereign_territories]
        out: list[BorderConflict] = []
        sids = tuple(p.polity_id for p in sovereign)
        if len(sovereign) >= 2:
            out.append(BorderConflict(territory_tag, year, "overlapping_sovereignty", sids, sids,
                                      f"{len(sovereign)} polities simultaneously sovereign over {territory_tag!r}"))
        if len(sovereign) >= 1 and others:
            out.append(BorderConflict(territory_tag, year, "disputed_claim",
                                      tuple(p.polity_id for p in others) + sids, sids,
                                      f"{territory_tag!r} claimed by non-sovereign polity(ies) "
                                      f"{[p.polity_id for p in others]}"))
        if not sovereign and len(others) >= 2:
            ids = tuple(p.polity_id for p in others)
            out.append(BorderConflict(territory_tag, year, "contested_claims", ids, (),
                                      f"{len(others)} polities claim {territory_tag!r} and none is sovereign"))
        return out

    def _resolve_year(self, ref: Any) -> Optional[int]:
        if _is_int(ref):
            return int(ref)
        if hasattr(ref, "year") and _is_int(ref.year):
            return int(ref.year)
        if isinstance(ref, str):
            if ref in self.events:
                return self.events[ref]
            if ref in self.treaties:
                return self.treaties[ref].signed_year
            if ref in self.polities:
                return self.polities[ref].start_year
        return None

    def detect_anachronisms(self, statement_year: int, referenced_entity_ids: Iterable[str],
                            sources: Iterable[HistoricalSource] = (),
                            causal_pairs: Iterable[tuple[Any, Any]] = ()) -> list[AnachronismFinding]:
        if not _is_int(statement_year):
            raise ValueError("statement_year must be an int")
        out: list[AnachronismFinding] = []
        for eid in referenced_entity_ids:
            if eid in self.polities:
                chk = self.check_polity_validity(eid, statement_year)
                kind = "polity_out_of_era"
            elif eid in self.treaties:
                chk = self.check_treaty_validity(eid, statement_year)
                kind = "treaty_out_of_era"
            else:
                out.append(AnachronismFinding("unknown_entity", str(eid), statement_year, "warning",
                                              f"referenced entity {eid!r} is not in the chronology"))
                continue
            if not chk.is_valid:
                out.append(AnachronismFinding(kind, eid, statement_year, "error", chk.detail))
        for s in sources:
            if s.is_anachronistic:
                out.append(AnachronismFinding(
                    "source_predates_event", s.source_id, statement_year, "error",
                    f"source {s.source_id!r} created {s.creation_year} before the event it describes ({s.event_year})"))
        for cause, effect in causal_pairs:
            cy, ey = self._resolve_year(cause), self._resolve_year(effect)
            label = f"{getattr(cause, 'event_id', cause)}->{getattr(effect, 'event_id', effect)}"
            if cy is None or ey is None:
                out.append(AnachronismFinding("unresolvable_causal_reference", label, statement_year, "warning",
                                              "cannot resolve a year for cause and/or effect"))
            elif ey < cy:
                out.append(AnachronismFinding("effect_precedes_cause", label, statement_year, "error",
                                              f"effect dated {ey} precedes its putative cause dated {cy}"))
        return out

    # -- lazy knowledge-graph integration ---------------------------------------------
    def _verified_claim_dicts(self) -> list[dict[str, Any]]:
        def base(**kw: Any) -> dict[str, Any]:
            d: dict[str, Any] = dict(asset_id="", domain="history", subdomain="chronology", claim_type="historical",
                                     source_type="authoritative_direct", verification_status="verified",
                                     confidence=0.9)
            d.update(kw)
            return d
        out: list[dict[str, Any]] = []
        for pid in sorted(self.polities):
            p = self.polities[pid]
            prov = p.provenance or f"authoritative:chronology_validator:{pid}"
            scope = "|".join(p.territory_tags) or "global"
            out.append(base(subject=p.name, predicate="existed_as_polity",
                            object=f"{p.name} ({p.start_year} to {p.end_year})",
                            valid_from_year=p.start_year, valid_to_year=p.end_year,
                            geographic_scope=scope, provenance_model_or_uri=prov))
            for terr in p.sovereign_territories:
                out.append(base(subject=p.name, predicate="holds_sovereignty_over", object=terr,
                                valid_from_year=p.start_year, valid_to_year=p.end_year,
                                geographic_scope=terr, provenance_model_or_uri=prov))
        for tid in sorted(self.treaties):
            t = self.treaties[tid]
            prov = t.provenance or f"authoritative:chronology_validator:{tid}"
            scope = "|".join(t.territory_tags) or "global"
            sig = ", ".join(self.polities[s].name for s in t.signatories)
            out.append(base(subject=t.name, predicate="in_force", object=f"signed by {sig}",
                            valid_from_year=t.signed_year, valid_to_year=t.end_year,
                            geographic_scope=scope, provenance_model_or_uri=prov))
            for s in t.signatories:
                out.append(base(subject=self.polities[s].name, predicate="signatory_of", object=t.name,
                                valid_from_year=t.signed_year, valid_to_year=t.end_year,
                                geographic_scope=scope, provenance_model_or_uri=prov))
        return out

    @staticmethod
    def _import_kg() -> Optional[tuple[Any, Any]]:
        try:
            from tools.cere_intelligence.cere_knowledge_graph_v1 import KnowledgeAsset, TemporalKnowledgeGraph
        except ImportError:
            return None
        return TemporalKnowledgeGraph, KnowledgeAsset

    def sync_verified_records_to_kg(self, kg: Any = None, force_local: bool = False) -> KGSyncReport:
        """Ingest polity/treaty records as authoritative 'historical' claims. Falls back to a local
        in-memory store when the knowledge graph module cannot be imported (or ``force_local``)."""
        claims = self._verified_claim_dicts()
        mod = None if force_local else self._import_kg()
        if mod is None:
            known = {(c["subject"], c["predicate"], c["object"], c["valid_from_year"], c["valid_to_year"])
                     for c in self._local_claims}
            ins = 0
            for c in claims:
                key = (c["subject"], c["predicate"], c["object"], c["valid_from_year"], c["valid_to_year"])
                if key not in known:
                    self._local_claims.append(c)
                    known.add(key)
                    ins += 1
            return KGSyncReport("local_fallback", len(claims), ins, len(claims) - ins, len(self._local_claims), now_et_iso())
        graph_cls, asset_cls = mod
        if kg is None:
            kg = getattr(self, "_kg", None) or graph_cls(":memory:")
        self._kg = kg
        rep = kg.ingest_authoritative_claims([asset_cls(**c) for c in claims])
        return KGSyncReport("knowledge_graph", len(claims), int(rep["inserted"]), int(rep["deduplicated"]),
                            int(rep["total_claims"]), now_et_iso())

    def _name_for(self, subject: str) -> str:
        if subject in self.polities:
            return self.polities[subject].name
        if subject in self.treaties:
            return self.treaties[subject].name
        return subject

    def query_at_year_via_kg(self, subject: str, year: int, kg: Any = None,
                             force_local: bool = False) -> list[dict[str, Any]]:
        """Point-in-time facts about ``subject`` (id or name) valid in ``year`` - never later facts."""
        if not _is_int(year):
            raise ValueError("year must be an int")
        name = self._name_for(subject)
        mod = None if force_local else self._import_kg()
        if mod is None:
            rows = [c for c in self._local_claims if c["subject"].casefold() == name.casefold()
                    and (c["valid_from_year"] is None or c["valid_from_year"] <= year)
                    and (c["valid_to_year"] is None or c["valid_to_year"] >= year)]
            return [{k: c[k] for k in ("subject", "predicate", "object", "valid_from_year", "valid_to_year")}
                    for c in sorted(rows, key=lambda c: (c["predicate"], c["object"]))]
        kg = kg if kg is not None else getattr(self, "_kg", None)
        if kg is None:
            kg = self._kg = mod[0](":memory:")
            kg.ingest_authoritative_claims([mod[1](**c) for c in self._verified_claim_dicts()])
        found = kg.query_at_time(name, as_of_year=year, verified_only=True)
        return [{"subject": a.subject, "predicate": a.predicate, "object": a.object,
                 "valid_from_year": a.valid_from_year, "valid_to_year": a.valid_to_year}
                for a in sorted(found, key=lambda a: (a.predicate, a.object))]

    def close(self) -> None:
        kg = getattr(self, "_kg", None)
        if kg is not None:
            kg.close()
            self._kg = None


# ======================================================================================
# Causal-chain & counterfactual historiography
# ======================================================================================
class ChronologicalParadoxError(ValueError):
    """A causal edge runs backward in time, or closes a loop."""


@dataclass(frozen=True)
class HistoricalEvent:
    event_id: str
    label: str
    year: int
    polity_ids: tuple[str, ...] = ()
    provenance: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.event_id, "event_id")
        _nonempty_str(self.label, "label")
        if not _is_int(self.year):
            raise ValueError("year must be an int (BCE negative, CE positive)")
        object.__setattr__(self, "polity_ids", tuple(self.polity_ids))


@dataclass(frozen=True)
class CausalEdge:
    cause_id: str
    effect_id: str
    mechanism: str
    evidence_strength: float
    supporting_source_ids: tuple[str, ...] = ()
    historiographical_school: str = ""
    alternative_explanations: tuple[str, ...] = ()
    is_contested: bool = False

    def __post_init__(self) -> None:
        _nonempty_str(self.cause_id, "cause_id")
        _nonempty_str(self.effect_id, "effect_id")
        _nonempty_str(self.mechanism, "mechanism")
        if not (0.0 <= _finite(self.evidence_strength, "evidence_strength") <= 1.0):
            raise ValueError("evidence_strength must be within [0, 1]")
        object.__setattr__(self, "supporting_source_ids", tuple(self.supporting_source_ids))
        object.__setattr__(self, "alternative_explanations", tuple(self.alternative_explanations))


@dataclass(frozen=True)
class CausalChain:
    event_ids: tuple[str, ...]
    edges: tuple[CausalEdge, ...]
    path_strength: float
    min_edge_strength: float
    contested_edge_count: int
    has_contested_edge: bool

    @property
    def length(self) -> int:
        return len(self.edges)


@dataclass(frozen=True)
class CounterfactualAnalysis:
    removed_event_id: str
    target_event_id: str
    total_paths: int
    disrupted_paths: tuple[CausalChain, ...]
    surviving_paths: tuple[CausalChain, ...]
    baseline_support: float
    surviving_support: float
    necessity_score: float
    alternative_explanations: tuple[str, ...]
    surviving_mechanisms: tuple[str, ...]
    involves_contested_edges: bool
    historiographical_uncertainty: str  # moderate | high  (never 'none')
    max_defensible_confidence: float    # strictly < 1: counterfactuals are never deterministic
    deterministic_certainty: bool       # always False
    note: str
    timestamp_et: str


class HistoricalCausalGraph:
    def __init__(self) -> None:
        self.events: dict[str, HistoricalEvent] = {}
        self._out: dict[str, list[CausalEdge]] = {}
        self._in: dict[str, list[CausalEdge]] = {}

    def add_event(self, event: HistoricalEvent) -> None:
        if event.event_id in self.events:
            raise ValueError(f"duplicate event_id {event.event_id!r}")
        self.events[event.event_id] = event
        self._out[event.event_id] = []
        self._in[event.event_id] = []

    def _reaches(self, src: str, dst: str) -> bool:
        stack, seen = [src], set()
        while stack:
            n = stack.pop()
            if n == dst:
                return True
            if n in seen:
                continue
            seen.add(n)
            stack.extend(e.effect_id for e in self._out[n])
        return False

    def add_edge(self, edge: CausalEdge) -> None:
        if edge.cause_id == edge.effect_id:
            raise ChronologicalParadoxError(f"self-causation on {edge.cause_id!r}")
        for eid in (edge.cause_id, edge.effect_id):
            if eid not in self.events:
                raise ValueError(f"unknown event {eid!r}")
        c, e = self.events[edge.cause_id], self.events[edge.effect_id]
        if c.year > e.year:
            raise ChronologicalParadoxError(
                f"cause {c.event_id!r} ({c.year}) is later than effect {e.event_id!r} ({e.year})")
        if any(x.effect_id == edge.effect_id for x in self._out[edge.cause_id]):
            raise ValueError(f"duplicate causal edge {edge.cause_id!r}->{edge.effect_id!r}")
        if self._reaches(edge.effect_id, edge.cause_id):
            raise ChronologicalParadoxError(f"edge {edge.cause_id!r}->{edge.effect_id!r} would close a causal cycle")
        self._out[edge.cause_id].append(edge)
        self._in[edge.effect_id].append(edge)

    def edges(self) -> list[CausalEdge]:
        return [e for k in sorted(self._out) for e in self._out[k]]

    @staticmethod
    def _chain(ids: Sequence[str], edges: Sequence[CausalEdge]) -> CausalChain:
        strength = 1.0
        for e in edges:
            strength *= e.evidence_strength
        n_con = sum(1 for e in edges if e.is_contested)
        return CausalChain(tuple(ids), tuple(edges), strength,
                           min((e.evidence_strength for e in edges), default=1.0), n_con, n_con > 0)

    def _paths(self, start: str, end: str, max_depth: int) -> list[CausalChain]:
        out: list[CausalChain] = []

        def dfs(node: str, ids: list[str], es: list[CausalEdge]) -> None:
            if node == end:
                out.append(self._chain(ids, es))
                return
            if len(es) >= max_depth:
                return
            for e in sorted(self._out[node], key=lambda x: x.effect_id):
                if e.effect_id in ids:  # cycle guard (graph is a DAG, but never trust it)
                    continue
                ids.append(e.effect_id)
                es.append(e)
                dfs(e.effect_id, ids, es)
                ids.pop()
                es.pop()

        dfs(start, [start], [])
        return out

    def trace_causal_chains(self, start_event_id: str, end_event_id: str, max_depth: int = 8) -> list[CausalChain]:
        for eid in (start_event_id, end_event_id):
            if eid not in self.events:
                raise ValueError(f"unknown event {eid!r}")
        if not _is_int(max_depth) or max_depth < 1:
            raise ValueError("max_depth must be an int >= 1")
        if start_event_id == end_event_id:
            return []
        chains = self._paths(start_event_id, end_event_id, max_depth)
        return sorted(chains, key=lambda c: (-c.path_strength, c.length, c.event_ids))

    def _ancestors(self, target: str) -> set[str]:
        seen: set[str] = set()
        stack = [target]
        while stack:
            n = stack.pop()
            for e in self._in[n]:
                if e.cause_id not in seen:
                    seen.add(e.cause_id)
                    stack.append(e.cause_id)
        return seen

    def evaluate_counterfactual(self, removed_event_id: str, target_event_id: str,
                                max_depth: int = 8) -> CounterfactualAnalysis:
        """Structural 'what if X had not happened' for target T: every causal chain from a root
        ancestor to T is enumerated; chains through X are disrupted. Necessity = 1 - S_surviving / S_all
        where S is the noisy-OR of chain strengths. This is structure, not proof: uncertainty is
        always reported and certainty is capped below 1."""
        for eid in (removed_event_id, target_event_id):
            if eid not in self.events:
                raise ValueError(f"unknown event {eid!r}")
        if removed_event_id == target_event_id:
            raise ValueError("removed and target events must differ")
        anc = self._ancestors(target_event_id)
        roots = sorted(a for a in anc if not self._in[a])
        paths: list[CausalChain] = []
        for r in roots:
            paths.extend(self._paths(r, target_event_id, max_depth))
        paths.sort(key=lambda c: (-c.path_strength, c.length, c.event_ids))
        disrupted = tuple(p for p in paths if removed_event_id in p.event_ids)
        surviving = tuple(p for p in paths if removed_event_id not in p.event_ids)
        base = _noisy_or(p.path_strength for p in paths)
        surv = _noisy_or(p.path_strength for p in surviving)
        necessity = 0.0 if base <= 0.0 or not disrupted else min(1.0, max(0.0, 1.0 - surv / base))
        alts = tuple(sorted({a for p in paths for e in p.edges for a in e.alternative_explanations}))
        mechs = tuple(sorted({e.mechanism for p in surviving for e in p.edges}))
        contested = any(p.has_contested_edge for p in paths)
        confidence = 0.95 - 0.10 * min(len(alts), 3) - (0.10 if contested else 0.0)
        if not paths:
            note = "no recorded causal chain to the target; nothing can be said structurally"
        elif not disrupted:
            note = "removed event lies on no recorded chain to the target (structurally irrelevant in this record)"
        elif not surviving:
            note = "every recorded chain passes through the removed event; the record offers no alternative route"
        else:
            note = "recorded alternative routes survive removal; necessity is partial"
        note += ("; counterfactual historiography is interpretive, the record is incomplete, "
                 "and no deterministic conclusion is warranted")
        return CounterfactualAnalysis(
            removed_event_id, target_event_id, len(paths), disrupted, surviving, base, surv, necessity, alts,
            mechs, contested, "high" if (contested or alts) else "moderate", max(0.05, confidence), False,
            note, now_et_iso())


# ======================================================================================
# Verification suite and horizontal export
# ======================================================================================
def _src(sid: str, typ: str = "primary", group: Optional[str] = None, creation: int = 1000, event: int = 1000,
         stance: str = "supports", rel: float = 0.75, bias: float = 0.0) -> HistoricalSource:
    return HistoricalSource(sid, f"Title {sid}", f"Author {sid}", typ, creation, event, f"archive:{sid}",
                            group or f"grp-{sid}", rel, bias, stance)


def _fixture_validator() -> ChronologyValidator:
    cv = ChronologyValidator(events={"ev_unification": -221})
    cv.add_polity(PolityRecord("rep", "Roman Republic", -509, -27, ("italia", "sicilia"), ("italia",), "Livy; Fasti"))
    cv.add_polity(PolityRecord("emp", "Roman Empire", -27, 476, ("italia", "gallia", "aegyptus"),
                               ("italia", "gallia", "aegyptus"), "Res Gestae"))
    cv.add_polity(PolityRecord("carth", "Carthage", -814, -146, ("africa", "sicilia"), ("africa",), "Polybius"))
    cv.add_polity(PolityRecord("hre", "Holy Roman Empire", 962, 1806, ("germania", "italia"), ("germania",)))
    cv.add_polity(PolityRecord("fr", "Kingdom of France", 987, 1792, ("gallia", "germania"), ("gallia",)))
    cv.add_treaty(TreatyRecord("t_lutatius", "Treaty of Lutatius", -241, -218, ("rep", "carth"), ("sicilia",)))
    cv.add_treaty(TreatyRecord("t_concord", "Concord of Worms", 1122, None, ("hre", "fr"), ("germania",)))
    return cv


class HistoryLab:
    DOMAIN_ID = DOMAIN_ID
    DEFAULT_STORAGE_ROOT = DEFAULT_STORAGE_ROOT
    CAPABILITIES = (
        "primary_source_corroboration", "temporal_proximity_weighting", "independence_group_discounting",
        "epistemic_partition", "polity_treaty_chronology", "border_conflict_detection", "anachronism_detection",
        "knowledge_graph_point_in_time", "causal_graph_chronology_guard", "counterfactual_historiography",
    )

    def __init__(self, storage_root: "str | Path | None" = None) -> None:
        self.storage_root = Path(storage_root) if storage_root is not None else DEFAULT_STORAGE_ROOT

    @staticmethod
    def _h01(v: _Verdict) -> None:
        eng = CorroborationEngine(decay_years=100.0)
        s = _src("a", "primary", creation=1050, event=1000, rel=0.8, bias=0.5)
        want = 1.0 * 0.8 * (1 - 0.6 * 0.5) * math.exp(-0.5)
        v.close(eng.base_weight(s), want, 1e-15, "tier*rel*bias*proximity")
        v.close(eng.temporal_proximity(_src("p", creation=1000, event=1000)), 1.0, 0.0, "no gap => proximity 1")
        v.close(eng.temporal_proximity(_src("p", creation=1100, event=1000)), math.exp(-1.0), 1e-15, "gap=decay => 1/e")
        v.close(eng.base_weight(_src("n", bias=-0.5)), eng.base_weight(_src("n2", bias=0.5)), 1e-15, "bias symmetric")
        order = [eng.base_weight(_src("x", t)) for t in ("primary", "archival_official", "archaeological", "secondary", "tertiary")]
        v.expect(order[0] > order[1] >= order[2] > order[3] > order[4], "tier ordering primary > ... > tertiary")
        ana = _src("an", creation=900, event=1000)
        v.expect(ana.is_anachronistic and eng.base_weight(ana) == 0.0, "creation<event flagged, weight 0")
        v.expect(eng.weigh_sources([ana])["an"].anachronistic, "weight record flags anachronism")
        v.raises(ValueError, lambda: _src("bad", "folklore"), "bad source_type rejected")
        v.raises(ValueError, lambda: _src("bad", stance="maybe"), "bad stance rejected")
        v.raises(ValueError, lambda: _src("bad", bias=1.5), "bias out of range rejected")

    @staticmethod
    def _h02(v: _Verdict) -> None:
        eng = CorroborationEngine()
        copies = [_src(f"c{i}", group="lost-chronicle", rel=0.7 - 0.01 * i) for i in range(3)]
        w = eng.weigh_sources(copies)
        for i, s in enumerate(copies):
            v.close(w[s.source_id].independence_discount, 1.0 / (1 + i), 1e-15, f"group discount idx {i}")
            v.close(w[s.source_id].effective_weight, eng.base_weight(s) / (1 + i), 1e-15, "effective = base/(1+idx)")
        indep = [_src(f"i{i}", rel=0.7 - 0.01 * i) for i in range(3)]
        wi = eng.weigh_sources(indep)
        v.expect(all(x.independence_discount == 1.0 for x in wi.values()), "independent sources undiscounted")
        c_copy = _noisy_or(x.effective_weight for x in w.values())
        c_ind = _noisy_or(x.effective_weight for x in wi.values())
        v.expect(c_copy < c_ind, "copies corroborate less than independent sources")
        v.expect(len({x.group_index for x in w.values()}) == 3, "distinct group indices")

    @staticmethod
    def _h03(v: _Verdict) -> None:
        eng = CorroborationEngine()

        def cat(*srcs: HistoricalSource, kind: str = "factual") -> str:
            return eng.evaluate_claim(HistoricalClaim("c", "stmt", kind, 1000, tuple(srcs))).category
        v.expect(cat(_src("a"), _src("b")) == CAT_ESTABLISHED, "2 independent primary => established")
        v.expect(cat(_src("a", "archival_official"), _src("b", "archaeological")) == CAT_ESTABLISHED, "mixed primary tier")
        v.expect(cat(_src("a")) == CAT_INSUFFICIENT, "single primary => insufficient")
        v.expect(cat(_src("a", group="g"), _src("b", group="g")) == CAT_INSUFFICIENT, "copies of one chronicle => insufficient")
        v.expect(cat(_src("a", creation=900), _src("b", creation=900)) == CAT_INSUFFICIENT, "anachronistic-only => insufficient")
        v.expect(cat(_src("a", rel=0.2), _src("b", rel=0.2)) == CAT_INSUFFICIENT, "weak sources => insufficient")
        v.expect(cat(_src("a"), _src("b"), _src("z", creation=900)) == CAT_ESTABLISHED, "anachronistic extra ignored")
        r = eng.evaluate_claim(HistoricalClaim("c", "s", "factual", 1000, (_src("a"), _src("b"), _src("z", creation=900))))
        v.expect(r.anachronistic_source_ids == ("z",) and r.independent_primary_groups == 2, "defect listed, groups=2")
        v.close(r.primary_support_score, _noisy_or([0.75, 0.75]), 1e-15, "noisy-OR corroboration")

    @staticmethod
    def _h04(v: _Verdict) -> None:
        eng = CorroborationEngine()
        many = tuple(_src(f"p{i}", rel=0.95) for i in range(6))
        r = eng.evaluate_claim(HistoricalClaim("i1", "The war was caused by economic decline", "interpretation", 1000, many))
        v.expect(r.category == CAT_INTERPRETATION and not r.is_established, "interpretation never established")
        v.expect(r.independent_primary_groups == 6 and r.primary_support_score > 0.99, "even with overwhelming primaries")
        sec = tuple(_src(f"s{i}", "secondary", rel=0.99) for i in range(4))
        r2 = eng.evaluate_claim(HistoricalClaim("f1", "Battle happened at X", "factual", 1000, sec))
        v.expect(r2.category == CAT_INTERPRETATION, "secondary-only support => historiography")
        r3 = eng.evaluate_claim(HistoricalClaim("f2", "weak secondary", "factual", 1000, (_src("s", "tertiary"),)))
        v.expect(r3.category == CAT_INSUFFICIENT, "single tertiary => insufficient")
        r4 = eng.evaluate_claim(HistoricalClaim("f3", "mixed", "observational", 1000, (_src("p"), _src("s", "secondary", rel=0.99), _src("t", "secondary", rel=0.99))))
        v.expect(r4.category != CAT_ESTABLISHED, "one primary + secondaries not established")
        v.raises(ValueError, lambda: HistoricalClaim("x", "s", "dogma"), "bad claim_kind rejected")

    @staticmethod
    def _h05(v: _Verdict) -> None:
        eng = CorroborationEngine()
        pro = (_src("a"), _src("b"))
        con = _src("c", stance="contradicts", rel=0.8)
        r = eng.evaluate_claim(HistoricalClaim("k", "s", "factual", 1000, pro + (con,)))
        v.expect(r.category == CAT_CONTESTED, "strong primary contradiction => contested")
        v.expect(r.primary_contradiction_score > 0 and r.primary_support_score > 0, "both sides scored")
        weak = _src("w", "tertiary", stance="contradicts", rel=0.3)
        r2 = eng.evaluate_claim(HistoricalClaim("k2", "s", "factual", 1000, pro + (weak,)))
        v.expect(r2.category == CAT_ESTABLISHED, "negligible tertiary dissent does not block")
        ctx = _src("x", stance="contextualizes")
        r3 = eng.evaluate_claim(HistoricalClaim("k3", "s", "factual", 1000, pro + (ctx,)))
        v.close(r3.support_score, r.support_score, 1e-15, "contextualizing sources add no support")
        claims = [
            HistoricalClaim("e", "s", "factual", 1000, pro), HistoricalClaim("i", "s", "interpretation", 1000, pro),
            HistoricalClaim("c", "s", "factual", 1000, pro + (con,)), HistoricalClaim("n", "s", "factual", 1000, (_src("q"),)),
        ]
        part = eng.partition_claims(claims)
        ids = part.ids()
        v.expect(ids[CAT_ESTABLISHED] == ["e"] and ids["historiographical_interpretations"] == ["i"]
                 and ids["contested_claims"] == ["c"] and ids["insufficient_evidence"] == ["n"], "explicit 4-way partition")
        v.expect(part.total == 4, "partition exhaustive and disjoint")
        v.raises(ValueError, lambda: eng.partition_claims([claims[0], claims[0]]), "duplicate claim ids rejected")

    @staticmethod
    def _h06(v: _Verdict) -> None:
        cv = _fixture_validator()
        v.expect(cv.check_polity_validity("rep", -509).is_valid and cv.check_polity_validity("rep", -27).is_valid, "inclusive bounds (BCE)")
        v.expect(cv.check_polity_validity("rep", -510).status == "not_yet_existing", "before start")
        c = cv.check_polity_validity("rep", -26)
        v.expect(c.status == "no_longer_existing" and c.years_outside == 1, "after end by exactly 1y")
        v.expect(cv.check_polity_validity("emp", 14).is_valid, "CE year valid")
        v.expect(cv.check_polity_validity("nowhere", 0).status == "unknown_entity", "unknown polity")
        v.raises(ValueError, lambda: PolityRecord("x", "X", 10, 5, ()), "start>end rejected")
        v.raises(ValueError, lambda: PolityRecord("x", "X", 1.5, 5, ()), "non-int year rejected")  # type: ignore[arg-type]
        v.expect(PolityRecord("b", "B", -300, -200, ("t",)).active_at(-250), "BCE interval membership")
        v.expect(cv.check_polity_validity("carth", -146).is_valid and not cv.check_polity_validity("carth", -145).is_valid,
                 "Carthage ends -146")

    @staticmethod
    def _h07(v: _Verdict) -> None:
        cv = _fixture_validator()
        v.expect(cv.check_treaty_validity("t_lutatius", -241).is_valid, "treaty valid at signing")
        v.expect(cv.check_treaty_validity("t_lutatius", -218).is_valid, "treaty valid at end year")
        v.expect(cv.check_treaty_validity("t_lutatius", -250).status == "not_yet_existing", "treaty before signing")
        v.expect(cv.check_treaty_validity("t_lutatius", -217).status == "no_longer_existing", "treaty after end")
        v.expect(cv.check_treaty_validity("t_concord", 1900).is_valid, "open-ended treaty still in force")
        v.expect(cv.check_treaty_validity("nope", 0).status == "unknown_entity", "unknown treaty")
        ov = cv.check_border_conflicts("italia", -27)
        v.expect([b.kind for b in ov] == ["overlapping_sovereignty"] and set(ov[0].polity_ids) == {"rep", "emp"},
                 "two sovereigns in the transition year")
        v.expect(cv.check_border_conflicts("italia", -100) == [], "single sovereign => no conflict")
        dc = cv.check_border_conflicts("sicilia", -250)
        v.expect([b.kind for b in dc] == ["contested_claims"], "two non-sovereign claimants")
        dc2 = cv.check_border_conflicts("germania", 1000)
        v.expect([b.kind for b in dc2] == ["disputed_claim"] and dc2[0].sovereign_polity_ids == ("hre",), "claim vs sovereign")
        v.expect(cv.check_border_conflicts("italia", -600) == [], "no polity active")
        v.raises(ValueError, lambda: TreatyRecord("t", "T", 10, 5, ("a", "b")), "end<signed rejected")
        v.raises(ValueError, lambda: cv.add_treaty(TreatyRecord("tx", "TX", 1, 2, ("rep", "ghost"))), "unknown signatory rejected")

    @staticmethod
    def _h08(v: _Verdict) -> None:
        cv = _fixture_validator()
        f = cv.detect_anachronisms(-300, ["emp", "rep", "carth"])
        v.expect([(x.kind, x.subject_id) for x in f] == [("polity_out_of_era", "emp")], "Roman Empire in 300 BCE flagged")
        f2 = cv.detect_anachronisms(-100, ["t_lutatius", "ghost"])
        v.expect({(x.kind, x.subject_id) for x in f2} == {("treaty_out_of_era", "t_lutatius"), ("unknown_entity", "ghost")}, "treaty & unknown")
        f3 = cv.detect_anachronisms(1000, [], sources=[_src("late", creation=1000, event=1100), _src("ok")])
        v.expect([x.kind for x in f3] == ["source_predates_event"] and f3[0].subject_id == "late", "source predating its event")
        f4 = cv.detect_anachronisms(0, [], causal_pairs=[(1914, 1900), (10, 20), ("t_lutatius", "ev_unification"), ("emp", "rep"), ("?", 5)])
        kinds = [(x.kind, x.subject_id) for x in f4]
        v.expect(("effect_precedes_cause", "1914->1900") in kinds and ("effect_precedes_cause", "emp->rep") in kinds, "effect<cause flagged")
        v.expect(not any(k[1] in ("10->20", "t_lutatius->ev_unification") for k in kinds), "valid causal order passes")
        v.expect(("unresolvable_causal_reference", "?->5") in kinds, "unresolvable reference reported")
        v.expect(cv.detect_anachronisms(-100, ["rep"]) == [], "clean statement => no findings")

    @staticmethod
    def _h09(v: _Verdict) -> None:
        cv = _fixture_validator()
        try:
            rep_kg = cv.sync_verified_records_to_kg()
            rep_loc = _fixture_validator().sync_verified_records_to_kg(force_local=True)
            v.expect(rep_kg.prepared == rep_loc.prepared > 0, "same claims prepared")
            v.expect(rep_kg.inserted == rep_kg.prepared and rep_kg.total_claims == rep_kg.prepared, "all ingested once")
            again = cv.sync_verified_records_to_kg()
            v.expect(again.inserted == 0 and again.deduplicated == again.prepared, "idempotent re-sync")
            loc = _fixture_validator()
            loc.sync_verified_records_to_kg(force_local=True)
            for name, year in (("Roman Republic", -100), ("rep", -27), ("Roman Empire", 100), ("Carthage", -146),
                               ("t_lutatius", -230), ("Holy Roman Empire", 1500)):
                got = cv.query_at_year_via_kg(name, year)
                want = loc.query_at_year_via_kg(name, year, force_local=True)
                v.expect(got == want and len(got) > 0, f"KG == local for {name}@{year}")
            v.expect(cv.query_at_year_via_kg("Roman Empire", -100) == [], "no anachronistic leakage before founding")
            v.expect(cv.query_at_year_via_kg("Roman Republic", 100) == [], "no facts after dissolution")
            v.expect(any(r["predicate"] == "holds_sovereignty_over" for r in cv.query_at_year_via_kg("Roman Republic", -100)), "sovereignty facts")
        finally:
            cv.close()

    @staticmethod
    def _h10(v: _Verdict) -> None:
        g = HistoricalCausalGraph()
        for eid, y in (("A", 1900), ("B", 1910), ("C", 1912), ("D", 1920), ("E", 1915)):
            g.add_event(HistoricalEvent(eid, f"event {eid}", y))
        g.add_edge(CausalEdge("A", "B", "alliance", 0.8, ("s1",), "diplomatic", ("miscalculation",)))
        g.add_edge(CausalEdge("B", "D", "mobilisation", 0.7, (), "military", (), True))
        g.add_edge(CausalEdge("A", "C", "arms race", 0.6))
        g.add_edge(CausalEdge("C", "D", "escalation", 0.5))
        g.add_edge(CausalEdge("E", "D", "crisis", 0.4, (), "", ("domestic politics",)))
        v.raises(ChronologicalParadoxError, lambda: g.add_edge(CausalEdge("D", "A", "retro", 0.5)), "backward edge rejected")
        v.raises(ChronologicalParadoxError, lambda: g.add_edge(CausalEdge("A", "A", "self", 0.5)), "self-loop rejected")
        g.add_event(HistoricalEvent("F", "same-year f", 1920))
        g.add_edge(CausalEdge("D", "F", "same year ok", 0.5))
        v.raises(ChronologicalParadoxError, lambda: g.add_edge(CausalEdge("F", "D", "loop", 0.5)), "same-year cycle rejected")
        ch = g.trace_causal_chains("A", "D")
        v.expect([c.event_ids for c in ch] == [("A", "B", "D"), ("A", "C", "D")], "chains ordered by strength")
        v.close(ch[0].path_strength, 0.56, 1e-15, "product strength A-B-D")
        v.close(ch[1].path_strength, 0.30, 1e-15, "product strength A-C-D")
        v.expect(ch[0].has_contested_edge and not ch[1].has_contested_edge, "contested flag per chain")
        v.expect(g.trace_causal_chains("A", "D", max_depth=1) == [], "depth limit honoured")
        v.expect(g.trace_causal_chains("D", "A") == [], "no backward chains")
        cf = g.evaluate_counterfactual("B", "D")
        base = 1 - (1 - 0.56) * (1 - 0.30) * (1 - 0.40)
        surv = 1 - (1 - 0.30) * (1 - 0.40)
        v.close(cf.baseline_support, base, 1e-15, "baseline noisy-OR")
        v.close(cf.necessity_score, 1 - surv / base, 1e-15, "necessity score")
        v.expect(cf.total_paths == 3 and len(cf.disrupted_paths) == 1 and len(cf.surviving_paths) == 2, "disrupted vs surviving")
        v.expect(cf.alternative_explanations == ("domestic politics", "miscalculation"), "alternatives collected")
        v.expect(not cf.deterministic_certainty and cf.max_defensible_confidence < 1.0 and cf.historiographical_uncertainty == "high",
                 "uncertainty flagged, never deterministic")
        only = HistoricalCausalGraph()
        for eid, y in (("X", 1), ("Y", 2), ("Z", 3)):
            only.add_event(HistoricalEvent(eid, eid, y))
        only.add_edge(CausalEdge("X", "Y", "m1", 0.9))
        only.add_edge(CausalEdge("Y", "Z", "m2", 0.9))
        sole = only.evaluate_counterfactual("Y", "Z")
        v.close(sole.necessity_score, 1.0, 1e-15, "sole route => structural necessity 1")
        v.expect(not sole.deterministic_certainty and sole.max_defensible_confidence < 1.0, "even sole route not certain")
        irrelevant = g.evaluate_counterfactual("F", "D")
        v.close(irrelevant.necessity_score, 0.0, 0.0, "off-path event has zero necessity")

    def run_history_comp_10(self) -> DomainVerificationReport:
        checks = (
            ("HIS-C01", "Source weighting: tier, bias, proximity, anachronism", self._h01),
            ("HIS-C02", "Independence-group discounting", self._h02),
            ("HIS-C03", "Established-evidence gate", self._h03),
            ("HIS-C04", "Interpretations never established", self._h04),
            ("HIS-C05", "Contested claims & exhaustive 4-way partition", self._h05),
            ("HIS-C06", "Polity validity incl. BCE years", self._h06),
            ("HIS-C07", "Treaty validity & border conflicts", self._h07),
            ("HIS-C08", "Anachronism detection", self._h08),
            ("HIS-C09", "Knowledge-graph point-in-time (KG == local fallback)", self._h09),
            ("HIS-C10", "Causal graph guards, chains & counterfactual necessity", self._h10),
        )
        return DomainVerificationReport(DOMAIN_ID, "History-Comp-10", tuple(_run_check(*c) for c in checks), now_et_iso())

    def export_horizontal(self, register_with_sdk: bool = False) -> dict[str, Any]:
        report = self.run_history_comp_10()
        stable = {
            "domain_id": DOMAIN_ID,
            "storage_root": str(self.storage_root),
            "capabilities": list(self.CAPABILITIES),
            "checks": [(c.check_id, c.passed, c.assertions) for c in report.checks],
        }
        out: dict[str, Any] = {
            "domain_id": DOMAIN_ID,
            "storage_root": str(self.storage_root),
            "generated_at_et": now_et_iso(),
            "verification_suite": report.to_dict(),
            "capabilities": list(self.CAPABILITIES),
            "sha256": _canonical_sha256(stable),
        }
        if register_with_sdk:
            out["sdk_registration"] = _try_register_with_sdk(DOMAIN_ID, {k: out[k] for k in ("domain_id", "capabilities", "sha256")})
        return out

    def save_export(self, path: "str | Path") -> Path:
        """Write the export JSON to an explicit path (never implicit; never at import)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.export_horizontal(), indent=2, sort_keys=True), encoding="utf-8")
        return p
