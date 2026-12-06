"""Law Lab: deontic contract logic, regulatory rule trees and precedent resolution.

Every public report carries ``not_legal_advice=True`` and a ``jurisdiction_scope``. Stdlib only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, IntEnum
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

try:  # Optional: a parallel PR owns the shared SDK. Labs work standalone without it.
    from tools.cere_intelligence.domains import domain_sdk
except ImportError:  # pragma: no cover - depends on whether the SDK has landed
    domain_sdk = None  # type: ignore[assignment]

DOMAIN_ID = "law"
DEFAULT_STORAGE_ROOT = "/mnt/nas/Models/cere-intelligence-library/domains/law"
LAB_VERSION = "1.0.0"
PARENT_DOMAIN: str | None = None  # top-level canonical domain (see domain_sdk.CANONICAL_20_DOMAINS)
BENCHMARK_NAME = "Law-Comp-10"
ET = ZoneInfo("America/New_York")

# Safety boundaries: never contact / touch production serving surfaces.
BLOCKED_ENDPOINTS: tuple[str, ...] = (
    ":18307",
    "127.0.0.1:18307",
    "localhost:18307",
    "cere-t4.service",
)
BLOCKED_PATHS: tuple[str, ...] = ("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",)
PROD_GPU_INDEX = 1


def now_et_iso() -> str:
    """Current Eastern Time, ISO-8601 with UTC offset (never UTC / 'Z')."""
    return datetime.now(ET).replace(microsecond=0).isoformat()


def is_blocked_endpoint(endpoint: str) -> bool:
    """True when ``endpoint`` names a hard-blocked production surface."""
    text = str(endpoint).lower()
    return any(token.lower() in text for token in (*BLOCKED_ENDPOINTS, *BLOCKED_PATHS))


# --------------------------------------------------------------------------- #
# Self-contained fallbacks compatible with domain_sdk's 16-section contract.   #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _LocalDomainPermissions:
    """Field-for-field mirror of ``domain_sdk.DomainPermissions``."""

    live_execution: bool = False
    external_network: bool = False
    prod_endpoint_access: bool = False
    allowed_environments: tuple[str, ...] = ("simulation", "research")
    blocked_endpoints: tuple[str, ...] = BLOCKED_ENDPOINTS


@dataclass
class _LocalDomainManifest:
    """Field-for-field mirror of ``domain_sdk.DomainManifest`` (16-section contract)."""

    domain_id: str
    parent: str | None = None
    version: str = LAB_VERSION
    ontology: dict[str, Any] = field(default_factory=lambda: {"concepts": [], "relations": []})
    shared_capabilities: list[str] = field(default_factory=list)
    specialist_capabilities: list[str] = field(default_factory=list)
    data_sources: list[dict[str, Any]] = field(default_factory=list)
    math_engines: list[str] = field(default_factory=list)
    simulators: list[str] = field(default_factory=list)
    verification_gates: list[str] = field(default_factory=list)
    permissions: Any = field(default_factory=_LocalDomainPermissions)
    portability: dict[str, Any] = field(default_factory=dict)
    contribution_policy: dict[str, Any] = field(default_factory=dict)
    storage_root: str = ""
    benchmarks: list[str] = field(default_factory=list)
    safety_boundaries: dict[str, Any] = field(default_factory=dict)
    created_at_et: str = ""


@dataclass
class _LocalHorizontalCapabilityAsset:
    """Field-for-field mirror of ``domain_sdk.HorizontalCapabilityAsset``."""

    capability_id: str
    source_domain: str
    title: str
    summary: str
    asset_type: str
    verification_gate: str
    evidence: dict[str, Any]
    evidence_digest: str
    published_at_et: str
    adoption_lineage: list[dict[str, str]] = field(default_factory=list)


def _sdk_attr(name: str, local: type) -> type:
    """SDK type ``name`` when ``domain_sdk`` is loaded (resolved at call time), else the local mirror."""
    candidate = getattr(domain_sdk, name, None) if domain_sdk is not None else None
    return candidate if isinstance(candidate, type) else local


DomainPermissions = _sdk_attr("DomainPermissions", _LocalDomainPermissions)
DomainManifest = _sdk_attr("DomainManifest", _LocalDomainManifest)
HorizontalCapabilityAsset = _sdk_attr("HorizontalCapabilityAsset", _LocalHorizontalCapabilityAsset)


def _jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses / enums / tuples into JSON-safe plain data."""
    if isinstance(obj, Enum):
        return _jsonable(obj.value)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return sorted((_jsonable(v) for v in obj), key=repr)
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return repr(obj)
    if hasattr(obj, "tolist"):
        return _jsonable(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _jsonable(obj.to_dict())
    return obj


def to_plain_dict(obj: Any) -> dict[str, Any]:
    """Plain-dict view of any lab object (manifest, asset, report)."""
    out = _jsonable(obj)
    return out if isinstance(out, dict) else {"value": out}


def sha256_digest(payload: Any) -> str:
    """Deterministic ``sha256:<hex>`` digest of canonical JSON."""
    blob = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _assemble_manifest(
    *,
    ontology: dict[str, Any],
    shared_capabilities: Sequence[str],
    specialist_capabilities: Sequence[str],
    data_sources: Sequence[dict[str, Any]],
    math_engines: Sequence[str],
    simulators: Sequence[str],
    verification_gates: Sequence[str],
    benchmarks: Sequence[str],
    portability: dict[str, Any],
    contribution_policy: dict[str, Any],
    storage_root: str,
    created_at_et: str | None,
    extra_safety: Mapping[str, Any] | None = None,
) -> Any:
    """Real SDK manifest when ``domain_sdk`` is loaded (validated), else the local mirror."""
    permissions = _sdk_attr("DomainPermissions", _LocalDomainPermissions)(
        live_execution=False,
        external_network=False,
        prod_endpoint_access=False,
        allowed_environments=("simulation", "research"),
        blocked_endpoints=BLOCKED_ENDPOINTS,
    )
    manifest = _sdk_attr("DomainManifest", _LocalDomainManifest)(
        domain_id=DOMAIN_ID,
        parent=PARENT_DOMAIN,
        version=LAB_VERSION,
        ontology=ontology,
        shared_capabilities=list(shared_capabilities),
        specialist_capabilities=list(specialist_capabilities),
        data_sources=list(data_sources),
        math_engines=list(math_engines),
        simulators=list(simulators),
        verification_gates=list(verification_gates),
        permissions=permissions,
        portability=portability,
        contribution_policy=contribution_policy,
        storage_root=storage_root,
        benchmarks=list(benchmarks),
        safety_boundaries={
            "research_only": True,
            "blocked_endpoints": list(BLOCKED_ENDPOINTS),
            "audit_required": True,
            "blocked_paths": list(BLOCKED_PATHS),
            "prod_gpu_index_blocked": PROD_GPU_INDEX,
            "network_calls": False,
            "secrets_logged": False,
            **(extra_safety or {}),
        },
        created_at_et=created_at_et or now_et_iso(),
    )
    if hasattr(manifest, "validate"):
        manifest.validate()
    return manifest


def _assemble_assets(specs: Sequence[Mapping[str, Any]], published_at_et: str | None) -> list[Any]:
    stamp = published_at_et or now_et_iso()
    asset_cls = _sdk_attr("HorizontalCapabilityAsset", _LocalHorizontalCapabilityAsset)
    assets = []
    for spec in specs:
        evidence = {
            "benchmark": BENCHMARK_NAME,
            "entrypoint": f"{DOMAIN_ID}:{spec['entrypoint']}",
            "lab_version": LAB_VERSION,
            "tags": list(spec.get("tags", ())),
            "research_only": True,
        }
        # Digest is over the capability definition only (timestamp excluded => deterministic).
        digest = sha256_digest({"capability": spec["name"], "asset_type": spec["kind"], **evidence})
        assets.append(
            asset_cls(
                capability_id=f"{DOMAIN_ID}.{spec['name']}",
                source_domain=DOMAIN_ID,
                title=spec["name"],
                summary=spec["description"],
                asset_type=spec["kind"],
                verification_gate=BENCHMARK_NAME,
                evidence=evidence,
                evidence_digest=digest,
                published_at_et=stamp,
                adoption_lineage=[],
            )
        )
    return assets


def manifest_sections(manifest: Any) -> dict[str, Any]:
    """Plain-dict view of a manifest (works for SDK or local manifest types)."""
    return to_plain_dict(manifest)


# --------------------------------------------------------------------------- #
# Verification-suite helpers                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class CaseResult:
    case_id: str
    title: str
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _run_case(case_id: str, title: str, fn: Callable[[], tuple[bool, dict[str, Any]]]) -> CaseResult:
    try:
        ok, detail = fn()
        return CaseResult(case_id, title, bool(ok), detail)
    except Exception as exc:  # a crashing case is a failed case, never a crashed suite
        return CaseResult(case_id, title, False, {}, f"{type(exc).__name__}: {exc}")


@dataclass(kw_only=True)
class CompReport:
    benchmark: str
    domain_id: str
    passed: int
    total: int
    pass_rate: float
    verified_at_et: str
    cases: tuple[CaseResult, ...]


def _summarize(benchmark: str, cases: Sequence[CaseResult]) -> dict[str, Any]:
    passed = sum(1 for c in cases if c.passed)
    total = len(cases)
    return {
        "benchmark": benchmark,
        "domain_id": DOMAIN_ID,
        "passed": passed,
        "total": total,
        "pass_rate": passed / total if total else 0.0,
        "verified_at_et": now_et_iso(),
        "cases": tuple(cases),
    }


def _require_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


# =========================================================================== #
# Mandatory legal safety guard                                                 #
# =========================================================================== #
DEFAULT_JURISDICTION_SCOPE = "General / Contract"
NOT_LEGAL_ADVICE_NOTICE = "Automated analysis only; this is not legal advice."


def _guard(obj: Any) -> None:
    if getattr(obj, "not_legal_advice", None) is not True:
        raise ValueError("not_legal_advice must be True; automated analysis is not legal advice")
    js = getattr(obj, "jurisdiction_scope", None)
    if not isinstance(js, str) or not js.strip():
        raise ValueError("jurisdiction_scope must be a non-empty string")


class DeonticModality(str, Enum):
    OBLIGATED = "OBLIGATED"
    PERMITTED = "PERMITTED"
    PROHIBITED = "PROHIBITED"


@dataclass(frozen=True)
class DeonticClause:
    clause_id: str
    modality: DeonticModality
    party: str
    action: str
    condition: dict[str, Any] = field(default_factory=dict)
    deadline_days: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.clause_id, str) or not self.clause_id:
            raise ValueError("clause_id must be a non-empty string")
        object.__setattr__(self, "modality", DeonticModality(self.modality))
        if self.deadline_days is not None and (isinstance(self.deadline_days, bool) or not isinstance(self.deadline_days, int)):
            raise ValueError("deadline_days must be an int or None")


def conditions_overlap(c1: Mapping[str, Any], c2: Mapping[str, Any]) -> bool:
    """True iff some world state satisfies both: no shared key maps to different values."""
    return all(c1[k] == c2[k] for k in c1.keys() & c2.keys())


def _satisfies(condition: Mapping[str, Any], context: Mapping[str, Any]) -> bool:
    return all(k in context and context[k] == v for k, v in condition.items())


@dataclass(frozen=True)
class Contradiction:
    conflict_type: str
    severity: str
    clause_ids: tuple[str, ...]
    party: str
    action: str
    explanation: str


@dataclass(kw_only=True)
class ContractContradictionReport:
    is_consistent: bool
    contradictions: tuple[Contradiction, ...]
    analyzed_at_et: str
    clauses_analyzed: int = 0
    not_legal_advice: bool = True
    jurisdiction_scope: str = DEFAULT_JURISDICTION_SCOPE
    notice: str = NOT_LEGAL_ADVICE_NOTICE

    def __post_init__(self) -> None:
        _guard(self)


def detect_deontic_contradictions(
    clauses: Sequence[DeonticClause], *, jurisdiction_scope: str = DEFAULT_JURISDICTION_SCOPE
) -> ContractContradictionReport:
    found: list[Contradiction] = []
    seen_ids = set()
    for c in clauses:
        if c.clause_id in seen_ids:
            raise ValueError(f"duplicate clause_id: {c.clause_id}")
        seen_ids.add(c.clause_id)
    for i, a in enumerate(clauses):
        if a.deadline_days is not None and a.deadline_days < 0 and a.modality is DeonticModality.OBLIGATED:
            found.append(Contradiction(
                "impossible_deadline", "high", (a.clause_id,), a.party, a.action,
                f"{a.clause_id} has negative deadline_days={a.deadline_days}; it can never be satisfied"))
        for b in clauses[i + 1:]:
            if a.party != b.party or a.action != b.action or not conditions_overlap(a.condition, b.condition):
                continue
            mods = {a.modality, b.modality}
            ids = (a.clause_id, b.clause_id)
            if mods == {DeonticModality.OBLIGATED, DeonticModality.PROHIBITED}:
                found.append(Contradiction(
                    "obligated_vs_prohibited", "critical", ids, a.party, a.action,
                    f"{a.party} is both obligated and prohibited to '{a.action}' under overlapping conditions"))
            elif mods == {DeonticModality.PERMITTED, DeonticModality.PROHIBITED}:
                found.append(Contradiction(
                    "permitted_vs_prohibited", "high", ids, a.party, a.action,
                    f"'{a.action}' is both permitted and prohibited for {a.party} under overlapping conditions"))
            elif a.modality is b.modality is DeonticModality.OBLIGATED and (
                a.deadline_days != b.deadline_days and a.deadline_days is not None and b.deadline_days is not None
            ):
                found.append(Contradiction(
                    "incompatible_deadlines", "medium", ids, a.party, a.action,
                    f"duplicate obligations to '{a.action}' with different deadlines "
                    f"({a.deadline_days} vs {b.deadline_days} days)"))
    return ContractContradictionReport(
        is_consistent=not found,
        contradictions=tuple(found),
        analyzed_at_et=now_et_iso(),
        clauses_analyzed=len(clauses),
        jurisdiction_scope=jurisdiction_scope,
    )


@dataclass(frozen=True)
class ContractEvent:
    day: int
    party: str
    action: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Breach:
    breach_type: str  # commission_breach | omission_breach | deadline_breach
    clause_id: str
    party: str
    action: str
    day: int | None
    days_late: int | None = None
    detail: str = ""


@dataclass(kw_only=True)
class ContractComplianceReport:
    compliant: bool
    breaches: tuple[Breach, ...]
    satisfied_obligations: tuple[str, ...]
    verified_at_et: str
    permitted_actions_observed: tuple[str, ...] = ()
    not_legal_advice: bool = True
    jurisdiction_scope: str = DEFAULT_JURISDICTION_SCOPE
    notice: str = NOT_LEGAL_ADVICE_NOTICE

    def __post_init__(self) -> None:
        _guard(self)


def verify_contract_compliance(
    clauses: Sequence[DeonticClause],
    events: Sequence[ContractEvent],
    *,
    observation_end_day: int,
    trigger_day: int = 0,
    world_context: dict[str, Any] | None = None,
    jurisdiction_scope: str = DEFAULT_JURISDICTION_SCOPE,
) -> ContractComplianceReport:
    world = dict(world_context or {})
    breaches: list[Breach] = []
    satisfied: list[str] = []
    permitted: list[str] = []
    ordered = sorted(events, key=lambda e: (e.day, e.party, e.action))

    def merged(e: ContractEvent) -> dict[str, Any]:
        return {**world, **e.context}

    for cl in clauses:
        matching = [e for e in ordered if e.party == cl.party and e.action == cl.action]
        if cl.modality is DeonticModality.PROHIBITED:
            for e in matching:
                if e.day <= observation_end_day and _satisfies(cl.condition, merged(e)):
                    breaches.append(Breach("commission_breach", cl.clause_id, cl.party, cl.action, e.day,
                                           detail=f"prohibited action performed on day {e.day}"))
        elif cl.modality is DeonticModality.OBLIGATED:
            if not _satisfies(cl.condition, world):
                continue  # obligation not triggered in this world
            done = [e for e in matching if e.day <= observation_end_day and _satisfies(cl.condition, merged(e))]
            due = None if cl.deadline_days is None else trigger_day + cl.deadline_days
            if not done:
                if due is None or due <= observation_end_day:
                    breaches.append(Breach("omission_breach", cl.clause_id, cl.party, cl.action, due,
                                           detail="obligated action never performed"))
                continue
            first = done[0].day
            if due is not None and first > due:
                breaches.append(Breach("deadline_breach", cl.clause_id, cl.party, cl.action, first,
                                       days_late=first - due, detail=f"performed day {first}, due day {due}"))
            else:
                satisfied.append(cl.clause_id)
        else:
            if any(_satisfies(cl.condition, merged(e)) for e in matching):
                permitted.append(cl.clause_id)
    return ContractComplianceReport(
        compliant=not breaches,
        breaches=tuple(breaches),
        satisfied_obligations=tuple(satisfied),
        verified_at_et=now_et_iso(),
        permitted_actions_observed=tuple(permitted),
        jurisdiction_scope=jurisdiction_scope,
    )


# =========================================================================== #
# Statutory / regulatory compliance rule trees                                 #
# =========================================================================== #
_MISSING = object()


def _truthy(v: Any, _expected: Any) -> bool:
    return bool(v)


_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "eq": lambda v, e: v == e,
    "ne": lambda v, e: v != e,
    "gte": lambda v, e: v >= e,
    "lte": lambda v, e: v <= e,
    "gt": lambda v, e: v > e,
    "lt": lambda v, e: v < e,
    "in": lambda v, e: v in e,
    "not_in": lambda v, e: v not in e,
    "truthy": _truthy,
    "falsy": lambda v, e: not v,
    "contains_all": lambda v, e: all(x in v for x in e),
}


@dataclass(frozen=True)
class RuleNode:
    """Base type for rule-tree nodes."""

    def evaluate(self, facts: Mapping[str, Any]) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class RuleCheck(RuleNode):
    rule_id: str
    fact: str
    op: str
    expected: Any = None
    citation: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if self.op not in _OPS:
            raise ValueError(f"unknown operator {self.op!r}; valid: {sorted(_OPS)}")

    def _expected_value(self, facts: Mapping[str, Any]) -> Any:
        # ``expected`` of the form {"$fact": "name"} compares against another fact.
        if isinstance(self.expected, Mapping) and set(self.expected) == {"$fact"}:
            return facts.get(self.expected["$fact"], _MISSING)
        return self.expected

    def evaluate(self, facts: Mapping[str, Any]) -> dict[str, Any]:
        actual = facts.get(self.fact, _MISSING)
        expected = self._expected_value(facts)
        if actual is _MISSING or expected is _MISSING:
            ok, reason = False, "fact missing from evidence"
        else:
            try:
                ok, reason = bool(_OPS[self.op](actual, expected)), ""
            except TypeError:
                ok, reason = False, "fact has incompatible type for operator"
        return {
            "type": "check", "id": self.rule_id, "passed": ok, "fact": self.fact, "op": self.op,
            "expected": None if expected is _MISSING else expected,
            "actual": None if actual is _MISSING else actual,
            "citation": self.citation, "description": self.description, "reason": reason,
        }


@dataclass(frozen=True)
class AllOf(RuleNode):
    rule_id: str
    children: tuple[RuleNode, ...]
    citation: str = ""
    description: str = ""

    def evaluate(self, facts: Mapping[str, Any]) -> dict[str, Any]:
        kids = [c.evaluate(facts) for c in self.children]
        return {"type": "all_of", "id": self.rule_id, "passed": all(k["passed"] for k in kids),
                "citation": self.citation, "description": self.description, "children": kids}


@dataclass(frozen=True)
class AnyOf(RuleNode):
    rule_id: str
    children: tuple[RuleNode, ...]
    citation: str = ""
    description: str = ""

    def evaluate(self, facts: Mapping[str, Any]) -> dict[str, Any]:
        kids = [c.evaluate(facts) for c in self.children]
        return {"type": "any_of", "id": self.rule_id, "passed": any(k["passed"] for k in kids),
                "citation": self.citation, "description": self.description, "children": kids}


@dataclass(frozen=True)
class NotRule(RuleNode):
    rule_id: str
    child: RuleNode
    citation: str = ""
    description: str = ""

    def evaluate(self, facts: Mapping[str, Any]) -> dict[str, Any]:
        kid = self.child.evaluate(facts)
        return {"type": "not", "id": self.rule_id, "passed": not kid["passed"],
                "citation": self.citation, "description": self.description, "children": [kid]}


@dataclass(kw_only=True)
class ComplianceTreeReport:
    framework: str
    compliant: bool
    evidence_trail: dict[str, Any]
    failed_citations: tuple[str, ...]
    failed_rule_ids: tuple[str, ...]
    evaluated_at_et: str
    not_legal_advice: bool = True
    jurisdiction_scope: str = DEFAULT_JURISDICTION_SCOPE
    notice: str = NOT_LEGAL_ADVICE_NOTICE

    def __post_init__(self) -> None:
        _guard(self)


def _failed_leaves(trail: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Failing leaf checks that explain a failed tree (descends only where the failure originates)."""
    if trail["passed"]:
        return []
    kids = trail.get("children")
    if trail["type"] == "check" or not kids:
        return [trail]
    if trail["type"] == "not":
        return [trail]  # the negated condition held, which is itself the violation
    out: list[Mapping[str, Any]] = []
    for k in kids:
        out.extend(_failed_leaves(k))
    return out


def evaluate_compliance_tree(
    root: RuleNode, facts: Mapping[str, Any], *, framework: str, jurisdiction_scope: str
) -> ComplianceTreeReport:
    trail = root.evaluate(facts)
    failed = _failed_leaves(trail)
    return ComplianceTreeReport(
        framework=framework,
        compliant=bool(trail["passed"]),
        evidence_trail=trail,
        failed_citations=tuple(f["citation"] for f in failed if f["citation"]),
        failed_rule_ids=tuple(f["id"] for f in failed),
        evaluated_at_et=now_et_iso(),
        jurisdiction_scope=jurisdiction_scope,
    )


def build_gdpr_rule_tree() -> RuleNode:
    return AllOf("gdpr", (
        AnyOf("gdpr.lawful_basis", (
            RuleCheck("gdpr.consent", "consent_obtained", "truthy", citation="GDPR Art. 6(1)(a)"),
            RuleCheck("gdpr.contract", "contract_necessity", "truthy", citation="GDPR Art. 6(1)(b)"),
            RuleCheck("gdpr.legit_interest", "legitimate_interest_assessed", "truthy", citation="GDPR Art. 6(1)(f)"),
        ), citation="GDPR Art. 6", description="At least one lawful basis for processing"),
        RuleCheck("gdpr.minimization", "data_minimization_applied", "truthy", citation="GDPR Art. 5(1)(c)"),
        RuleCheck("gdpr.retention", "retention_days", "lte", {"$fact": "max_retention_days"}, citation="GDPR Art. 5(1)(e)"),
        RuleCheck("gdpr.breach_notification", "breach_notification_hours", "lte", 72, citation="GDPR Art. 33(1)"),
    ), description="GDPR core controller obligations")


def build_soc2_rule_tree() -> RuleNode:
    return AllOf("soc2", (
        RuleCheck("soc2.access_logging", "access_logging_enabled", "truthy", citation="SOC 2 CC7.2"),
        RuleCheck("soc2.mfa", "mfa_enforced", "truthy", citation="SOC 2 CC6.1"),
        RuleCheck("soc2.change_review", "change_peer_review", "truthy", citation="SOC 2 CC8.1"),
        RuleCheck("soc2.tls", "tls_in_transit", "truthy", citation="SOC 2 CC6.7"),
    ), description="SOC 2 security criteria subset")


def build_hipaa_rule_tree() -> RuleNode:
    return AllOf("hipaa", (
        AllOf("hipaa.phi_encryption", (
            RuleCheck("hipaa.enc_rest", "phi_encrypted_at_rest", "truthy", citation="45 CFR 164.312(a)(2)(iv)"),
            RuleCheck("hipaa.enc_transit", "phi_encrypted_in_transit", "truthy", citation="45 CFR 164.312(e)(1)"),
        ), citation="45 CFR 164.312"),
        RuleCheck("hipaa.baa", "baa_executed", "truthy", citation="45 CFR 164.308(b)(1)"),
        RuleCheck("hipaa.min_necessary", "minimum_necessary_access_control", "truthy", citation="45 CFR 164.502(b)"),
        RuleCheck("hipaa.audit_log", "immutable_audit_log", "truthy", citation="45 CFR 164.312(b)"),
    ), description="HIPAA Security/Privacy Rule subset")


EU_AI_ACT_RISK_TIERS = ("prohibited", "high_risk", "limited_risk", "minimal_risk")
_PROHIBITED_PRACTICES = ("social_scoring", "subliminal_manipulation", "realtime_remote_biometric_id_public",
                         "exploits_vulnerabilities", "untargeted_face_scraping")
_HIGH_RISK_DOMAINS = ("biometrics", "critical_infrastructure", "education", "employment", "essential_services",
                      "law_enforcement", "migration", "justice_democracy")
_TRANSPARENCY_TRIGGERS = ("interacts_with_humans", "generates_synthetic_content", "emotion_recognition")


def classify_eu_ai_act_risk_tier(system_profile: Mapping[str, Any]) -> str:
    """Tier from a profile with keys ``practices`` (list), ``use_domain`` (str), and boolean transparency flags."""
    practices = set(system_profile.get("practices", ()) or ())
    if practices & set(_PROHIBITED_PRACTICES):
        return "prohibited"
    if system_profile.get("use_domain") in _HIGH_RISK_DOMAINS or system_profile.get("safety_component_regulated_product"):
        return "high_risk"
    if any(system_profile.get(k) for k in _TRANSPARENCY_TRIGGERS):
        return "limited_risk"
    return "minimal_risk"


def build_eu_ai_act_rule_tree(risk_tier: str) -> RuleNode:
    """Compliance requirements that apply to ``risk_tier``."""
    if risk_tier not in EU_AI_ACT_RISK_TIERS:
        raise ValueError(f"risk_tier must be one of {EU_AI_ACT_RISK_TIERS}")
    if risk_tier == "prohibited":
        return AllOf("eu_ai_act.prohibited", (
            RuleCheck("eu_ai_act.art5", "prohibited_practice_present", "falsy", citation="EU AI Act Art. 5"),
        ), description="Prohibited practices cannot be made compliant by controls")
    if risk_tier == "high_risk":
        return AllOf("eu_ai_act.high_risk", (
            RuleCheck("eu_ai_act.art5", "prohibited_practice_present", "falsy", citation="EU AI Act Art. 5"),
            RuleCheck("eu_ai_act.human_oversight", "human_oversight", "truthy", citation="EU AI Act Art. 14"),
            RuleCheck("eu_ai_act.risk_mgmt", "risk_management_system", "truthy", citation="EU AI Act Art. 9"),
            RuleCheck("eu_ai_act.tech_docs", "technical_documentation", "truthy", citation="EU AI Act Art. 11"),
            RuleCheck("eu_ai_act.accuracy", "accuracy_robustness_testing", "truthy", citation="EU AI Act Art. 15"),
        ))
    if risk_tier == "limited_risk":
        return AllOf("eu_ai_act.limited_risk", (
            RuleCheck("eu_ai_act.art5", "prohibited_practice_present", "falsy", citation="EU AI Act Art. 5"),
            RuleCheck("eu_ai_act.transparency", "transparency_disclosure", "truthy", citation="EU AI Act Art. 50"),
        ))
    return AllOf("eu_ai_act.minimal_risk", (
        RuleCheck("eu_ai_act.art5", "prohibited_practice_present", "falsy", citation="EU AI Act Art. 5"),
    ))


@dataclass(kw_only=True)
class EUAIActAssessment:
    risk_tier: str
    report: ComplianceTreeReport
    not_legal_advice: bool = True
    jurisdiction_scope: str = "EU"

    def __post_init__(self) -> None:
        _guard(self)

    @property
    def compliant(self) -> bool:
        return self.report.compliant


def assess_eu_ai_act(system_profile: Mapping[str, Any], controls: Mapping[str, Any]) -> EUAIActAssessment:
    """Classify the system, then evaluate the tier's requirements against ``controls`` (facts)."""
    tier = classify_eu_ai_act_risk_tier(system_profile)
    facts = dict(controls)
    facts["prohibited_practice_present"] = tier == "prohibited"
    report = evaluate_compliance_tree(
        build_eu_ai_act_rule_tree(tier), facts, framework=f"EU AI Act ({tier})", jurisdiction_scope="EU")
    return EUAIActAssessment(risk_tier=tier, report=report)


def _eval_framework(tree: RuleNode, facts: Mapping[str, Any], framework: str, scope: str) -> ComplianceTreeReport:
    return evaluate_compliance_tree(tree, facts, framework=framework, jurisdiction_scope=scope)


# =========================================================================== #
# Precedent hierarchy & jurisdiction conflict resolution                        #
# =========================================================================== #
class CourtTier(IntEnum):
    ADMINISTRATIVE_AGENCY = 1
    TRIAL_COURT = 2
    APPELLATE_COURT = 3
    SUPREME_COURT = 4
    STATUTORY_ACT = 5
    CONSTITUTIONAL = 6


_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class LegalAuthority:
    authority_id: str
    title: str
    jurisdiction: str
    hierarchy_rank: int
    effective_date: str
    specificity_score: int
    holding: str
    issue_key: str
    overruled: bool = False

    def __post_init__(self) -> None:
        if not _ISO_DATE.match(self.effective_date or ""):
            raise ValueError("effective_date must be ISO YYYY-MM-DD")
        try:
            datetime.strptime(self.effective_date, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("effective_date must be a valid ISO date YYYY-MM-DD") from exc
        if not self.authority_id or not self.jurisdiction:
            raise ValueError("authority_id and jurisdiction must be non-empty")


CANONS = ("lex_superior", "lex_specialis", "lex_posterior")
_FEDERAL_JURISDICTIONS = ("US-FED", "US")


def jurisdiction_binds(authority_jurisdiction: str, target_jurisdiction: str) -> bool:
    """Authority binds a target when equal, when it is the target's parent (``US-CA-SF`` <- ``US-CA`` <- ``US-FED``),
    or federal (``US-FED``/``US``) for any ``US-*`` target. Sibling or foreign jurisdictions are persuasive only."""
    a, t = authority_jurisdiction.upper(), target_jurisdiction.upper()
    if a == t:
        return True
    if a in _FEDERAL_JURISDICTIONS and t.startswith("US-"):
        return True
    return t.startswith(a + "-")


@dataclass(kw_only=True)
class PrecedentResolutionReport:
    controlling_authority: LegalAuthority | None
    applied_canon: str | None
    binding_authorities: tuple[LegalAuthority, ...]
    persuasive_authorities: tuple[LegalAuthority, ...]
    superseded_authorities: tuple[LegalAuthority, ...]
    overruled_authorities: tuple[LegalAuthority, ...]
    resolved_at_et: str
    reasoning: tuple[str, ...] = ()
    not_legal_advice: bool = True
    jurisdiction_scope: str = ""

    def __post_init__(self) -> None:
        _guard(self)


def resolve_precedent_conflict(
    authorities: Sequence[LegalAuthority],
    *,
    target_jurisdiction: str,
    issue_key: str | None = None,
    canon_order: tuple[str, ...] = CANONS,
) -> PrecedentResolutionReport:
    if not isinstance(target_jurisdiction, str) or not target_jurisdiction.strip():
        raise ValueError("jurisdiction_scope must be a non-empty string")
    bad = [c for c in canon_order if c not in CANONS]
    if bad or not canon_order:
        raise ValueError(f"canon_order must be a non-empty subset of {CANONS}")
    pool = [a for a in authorities if issue_key is None or a.issue_key == issue_key]
    overruled = [a for a in pool if a.overruled]
    live = [a for a in pool if not a.overruled]
    binding = [a for a in live if jurisdiction_binds(a.jurisdiction, target_jurisdiction)]
    persuasive = [a for a in live if a not in binding]
    keyers: dict[str, Callable[[LegalAuthority], Any]] = {
        "lex_superior": lambda a: a.hierarchy_rank,
        "lex_specialis": lambda a: a.specificity_score,
        "lex_posterior": lambda a: a.effective_date,
    }
    candidates = list(binding)
    applied: str | None = None
    reasoning: list[str] = []
    if len(candidates) == 1:
        reasoning.append("single binding authority; no conflict to resolve")
    for canon in canon_order:
        if len(candidates) <= 1:
            break
        key = keyers[canon]
        best = max(key(a) for a in candidates)
        keep = [a for a in candidates if key(a) == best]
        if len(keep) < len(candidates):
            reasoning.append(f"{canon}: kept {[a.authority_id for a in keep]} (value {best})")
            candidates = keep
            if len(candidates) == 1:
                applied = canon
        else:
            reasoning.append(f"{canon}: no discrimination among {[a.authority_id for a in candidates]}")
    if len(candidates) > 1:  # irreducible tie: deterministic by id, flagged in reasoning
        candidates.sort(key=lambda a: a.authority_id)
        reasoning.append("canons exhausted with a tie; resolved deterministically by authority_id (needs human review)")
        applied = "tie_break_authority_id"
    controlling = candidates[0] if candidates else None
    superseded = [a for a in binding if a is not controlling]
    return PrecedentResolutionReport(
        controlling_authority=controlling,
        applied_canon=applied,
        binding_authorities=tuple(binding),
        persuasive_authorities=tuple(persuasive),
        superseded_authorities=tuple(superseded),
        overruled_authorities=tuple(overruled),
        resolved_at_et=now_et_iso(),
        reasoning=tuple(reasoning),
        jurisdiction_scope=target_jurisdiction,
    )


# =========================================================================== #
# Manifest, horizontal export, Law-Comp-10                                     #
# =========================================================================== #
@dataclass(kw_only=True)
class LawComp10Report(CompReport):
    not_legal_advice: bool = True
    jurisdiction_scope: str = "Multi-jurisdiction synthetic benchmark"

    def __post_init__(self) -> None:
        _guard(self)


def build_law_manifest(storage_root: str = DEFAULT_STORAGE_ROOT, *, created_at_et: str | None = None) -> Any:
    return _assemble_manifest(
        ontology={
            "concepts": ["clause", "party", "obligation", "event", "authority", "rule_tree", "statute", "precedent"],
            "relations": ["cites", "overrules", "binds", "obligates", "prohibits", "permits"],
            "entities": ["clause", "party", "obligation", "event", "authority", "rule_tree"],
            "modalities": [m.value for m in DeonticModality],
            "frameworks": ["GDPR", "SOC2", "HIPAA", "EU_AI_Act"],
            "canons": list(CANONS),
        },
        shared_capabilities=["evidence_trail", "deterministic_digest", "et_timestamps"],
        specialist_capabilities=[
            "detect_deontic_contradictions", "verify_contract_compliance", "evaluate_compliance_tree",
            "classify_eu_ai_act_risk_tier", "resolve_precedent_conflict",
        ],
        data_sources=[{"name": "caller_supplied_contracts_and_facts", "kind": "in_memory", "network": False}],
        math_engines=["deontic_condition_overlap", "boolean_rule_tree", "canon_lexicographic_ordering"],
        simulators=["event_trace_replay"],
        verification_gates=["Law-Comp-10", "not_legal_advice_guard", "jurisdiction_scope_required"],
        benchmarks=[BENCHMARK_NAME],
        portability={"python": ">=3.10", "dependencies": ["stdlib"], "network": False},
        contribution_policy={"requires_tests": True, "requires_not_legal_advice_flag": True, "secrets_in_artifacts": False},
        storage_root=storage_root,
        created_at_et=created_at_et,
        extra_safety={"not_legal_advice": True},
    )


def export_horizontal_capabilities(*, published_at_et: str | None = None) -> list[Any]:
    return _assemble_assets(
        [
            {"name": "deontic_contradiction_detector", "kind": "formal_verifier",
             "entrypoint": "detect_deontic_contradictions",
             "description": "Finds OBLIGATED/PROHIBITED/PERMITTED conflicts under overlapping conditions.",
             "tags": ["law", "contracts", "logic"]},
            {"name": "contract_compliance_tracer", "kind": "formal_verifier",
             "entrypoint": "verify_contract_compliance",
             "description": "Replays an event trace against deontic clauses for commission/omission/deadline breaches.",
             "tags": ["law", "contracts"]},
            {"name": "compliance_rule_tree", "kind": "rule_engine", "entrypoint": "evaluate_compliance_tree",
             "description": "Composable AND/OR/NOT rule trees with auditable evidence trails (GDPR, SOC2, HIPAA, EU AI Act).",
             "tags": ["law", "compliance"]},
            {"name": "precedent_resolver", "kind": "rule_engine", "entrypoint": "resolve_precedent_conflict",
             "description": "lex superior / specialis / posterior resolution with binding vs persuasive split.",
             "tags": ["law", "precedent"]},
        ],
        published_at_et,
    )


def run_law_comp_10() -> LawComp10Report:
    S = "Synthetic / Test"
    O, P, X = DeonticModality.OBLIGATED, DeonticModality.PROHIBITED, DeonticModality.PERMITTED

    def c1():
        r = detect_deontic_contradictions([DeonticClause("a", O, "vendor", "delete"), DeonticClause("b", P, "vendor", "delete")])
        return (not r.is_consistent and r.contradictions[0].conflict_type == "obligated_vs_prohibited"
                and r.contradictions[0].severity == "critical"), {}

    def c2():
        r = detect_deontic_contradictions([DeonticClause("a", X, "v", "share", {"x": 1}), DeonticClause("b", P, "v", "share")])
        return r.contradictions[0].conflict_type == "permitted_vs_prohibited", {}

    def c3():
        r = detect_deontic_contradictions([DeonticClause("a", O, "v", "store", {"region": "US"}),
                                           DeonticClause("b", P, "v", "store", {"region": "EU"})])
        return r.is_consistent, {}

    def c4():
        cl = [DeonticClause("o", O, "v", "pay", deadline_days=30)]
        late = verify_contract_compliance(cl, [ContractEvent(40, "v", "pay")], observation_end_day=60)
        ok = verify_contract_compliance(cl, [ContractEvent(20, "v", "pay")], observation_end_day=60)
        return (late.breaches[0].breach_type == "deadline_breach" and late.breaches[0].days_late == 10 and ok.compliant), {}

    def c5():
        r = verify_contract_compliance([DeonticClause("p", P, "v", "sell")], [ContractEvent(5, "v", "sell")], observation_end_day=10)
        return r.breaches[0].breach_type == "commission_breach", {}

    def c6():
        r = verify_contract_compliance([DeonticClause("o", O, "v", "report", deadline_days=7)], [], observation_end_day=10)
        return r.breaches[0].breach_type == "omission_breach", {}

    def c7():
        good = {"consent_obtained": True, "data_minimization_applied": True, "retention_days": 30,
                "max_retention_days": 90, "breach_notification_hours": 48}
        ok = _eval_framework(build_gdpr_rule_tree(), good, "GDPR", "EU")
        bad = _eval_framework(build_gdpr_rule_tree(), {**good, "breach_notification_hours": 96}, "GDPR", "EU")
        return ok.compliant and not bad.compliant and bad.failed_citations == ("GDPR Art. 33(1)",), {}

    def c8():
        a = assess_eu_ai_act({"use_domain": "employment"}, {"human_oversight": True, "risk_management_system": True,
                             "technical_documentation": True, "accuracy_robustness_testing": True})
        b = assess_eu_ai_act({"practices": ["social_scoring"]}, {})
        return a.risk_tier == "high_risk" and a.compliant and b.risk_tier == "prohibited" and not b.compliant, {}

    def c9():
        auths = [
            LegalAuthority("sc", "Supreme", "US-CA", 4, "2000-01-01", 1, "x", "i"),
            LegalAuthority("ap", "Appellate", "US-CA", 3, "2020-01-01", 9, "y", "i"),
            LegalAuthority("fr", "Foreign", "UK", 6, "2021-01-01", 9, "z", "i"),
        ]
        r = resolve_precedent_conflict(auths, target_jurisdiction="US-CA")
        return (r.controlling_authority.authority_id == "sc" and r.applied_canon == "lex_superior"
                and [a.authority_id for a in r.persuasive_authorities] == ["fr"]), {}

    def c10():
        try:
            ContractComplianceReport(compliant=True, breaches=(), satisfied_obligations=(), verified_at_et=now_et_iso(),
                                     not_legal_advice=False, jurisdiction_scope=S)
            return False, {}
        except ValueError:
            pass
        try:
            ContractComplianceReport(compliant=True, breaches=(), satisfied_obligations=(), verified_at_et=now_et_iso(),
                                     jurisdiction_scope="  ")
            return False, {}
        except ValueError:
            return True, {}

    cases = [
        _run_case("L01", "Obligated vs prohibited", c1), _run_case("L02", "Permitted vs prohibited", c2),
        _run_case("L03", "Disjoint conditions no conflict", c3), _run_case("L04", "Deadline breach", c4),
        _run_case("L05", "Commission breach", c5), _run_case("L06", "Omission breach", c6),
        _run_case("L07", "GDPR tree", c7), _run_case("L08", "EU AI Act tiers", c8),
        _run_case("L09", "Precedent lex superior", c9), _run_case("L10", "Legal-advice guard", c10),
    ]
    return LawComp10Report(**_summarize("Law-Comp-10", cases))
