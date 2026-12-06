"""Domain SDK: manifests, 20-domain registry, horizontal library, 3D matrix, transfer tracker.

Deterministic pure Python; no network access.  Timestamps are US Eastern Time.
Safety: ``:18307`` / ``cere-t4.service`` and the protected baseline telemetry
file are hard-blocked unconditionally.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping
from zoneinfo import ZoneInfo

ET_TIMEZONE = ZoneInfo("America/New_York")

HARD_BLOCKED_ENDPOINTS: tuple[str, ...] = (":18307", "cere-t4.service")
HARD_BLOCKED_PATHS: tuple[str, ...] = ("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",)

_DEFAULT_BLOCKED_ENDPOINTS: tuple[str, ...] = (
    ":18307",
    "127.0.0.1:18307",
    "localhost:18307",
    "cere-t4.service",
)
_STORAGE_PREFIX = "/mnt/nas/Models/cere-intelligence-library/domains/"
_DOMAIN_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
_PORT_RE = re.compile(r"(?<!\d)18307(?!\d)")

CONTRACT_SECTIONS: tuple[str, ...] = (
    "domain_id",
    "parent",
    "version",
    "ontology",
    "shared_capabilities",
    "specialist_capabilities",
    "data_sources",
    "math_engines",
    "simulators",
    "verification_gates",
    "permissions",
    "portability",
    "contribution_policy",
    "storage_root",
    "benchmarks",
    "safety_boundaries",
)


def et_now_iso() -> str:
    """Current Eastern Time as ISO-8601 (seconds resolution, offset suffix)."""
    return datetime.now(ET_TIMEZONE).replace(microsecond=0).isoformat()


def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    if isinstance(obj, tuple):
        return list(obj)
    return str(obj)


def compute_digest(payload: Any) -> str:
    """Deterministic ``sha256:<hex>`` digest of a JSON-serialisable payload."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default, ensure_ascii=True)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- errors
class DomainSDKError(Exception):
    """Base class for domain SDK errors."""


class ManifestValidationError(DomainSDKError, ValueError):
    """A domain manifest is structurally or semantically invalid."""


class EnvironmentBoundaryError(DomainSDKError, PermissionError):
    """An operation crossed a hard environment / production boundary."""


class ValidationGateError(DomainSDKError, ValueError):
    """A verification / evidence gate failed (fail-closed)."""


# --------------------------------------------------------------------------- safety
def assert_endpoint_safe(endpoint: str | None) -> None:
    """Unconditionally raise if ``endpoint`` references the protected production target."""
    if endpoint is None:
        return
    text = str(endpoint)
    lowered = text.lower()
    if _PORT_RE.search(text):
        raise EnvironmentBoundaryError(f"hard-blocked endpoint (port 18307 is production GPU 1): {text!r}")
    if "cere-t4.service" in lowered:
        raise EnvironmentBoundaryError(f"hard-blocked endpoint (cere-t4.service is production): {text!r}")
    for path in HARD_BLOCKED_PATHS:
        if path.lower() in lowered:
            raise EnvironmentBoundaryError(f"hard-blocked protected path: {text!r}")


# --------------------------------------------------------------------------- manifest
class Environment(str, Enum):
    SIMULATION = "simulation"
    RESEARCH = "research"
    PRODUCTION = "production"


@dataclass(frozen=True)
class DomainPermissions:
    live_execution: bool = False
    external_network: bool = False
    prod_endpoint_access: bool = False
    allowed_environments: tuple[str, ...] = ("simulation", "research")
    blocked_endpoints: tuple[str, ...] = _DEFAULT_BLOCKED_ENDPOINTS

    def to_dict(self) -> dict[str, Any]:
        return {
            "live_execution": self.live_execution,
            "external_network": self.external_network,
            "prod_endpoint_access": self.prod_endpoint_access,
            "allowed_environments": list(self.allowed_environments),
            "blocked_endpoints": list(self.blocked_endpoints),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DomainPermissions:
        if not isinstance(data, Mapping):
            raise ManifestValidationError("permissions must be a mapping")
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ManifestValidationError(f"unknown permission keys: {sorted(unknown)}")
        kwargs: dict[str, Any] = dict(data)
        for key in ("allowed_environments", "blocked_endpoints"):
            if key in kwargs:
                if not isinstance(kwargs[key], (list, tuple)):
                    raise ManifestValidationError(f"permissions.{key} must be a list")
                kwargs[key] = tuple(kwargs[key])
        return cls(**kwargs)


def _default_ontology() -> dict[str, Any]:
    return {"concepts": [], "relations": []}


def _default_portability() -> dict[str, Any]:
    return {"cross_model": True, "runtime_targets": ["cpu", "local_gpu"]}


def _default_contribution_policy() -> dict[str, Any]:
    return {
        "allow_horizontal_publish": True,
        "require_independent_verification": True,
        "min_evidence_score": 0.85,
    }


def _default_safety() -> dict[str, Any]:
    return {
        "research_only": True,
        "blocked_endpoints": list(_DEFAULT_BLOCKED_ENDPOINTS),
        "audit_required": True,
    }


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) and v for v in value)


@dataclass
class DomainManifest:
    """Standardised 16-section domain contract."""

    domain_id: str
    parent: str | None = None
    version: str = "0.1.0"
    ontology: dict[str, Any] = field(default_factory=_default_ontology)
    shared_capabilities: list[str] = field(default_factory=list)
    specialist_capabilities: list[str] = field(default_factory=list)
    data_sources: list[dict[str, Any]] = field(default_factory=list)
    math_engines: list[str] = field(default_factory=list)
    simulators: list[str] = field(default_factory=list)
    verification_gates: list[str] = field(default_factory=list)
    permissions: DomainPermissions = field(default_factory=DomainPermissions)
    portability: dict[str, Any] = field(default_factory=_default_portability)
    contribution_policy: dict[str, Any] = field(default_factory=_default_contribution_policy)
    storage_root: str = ""
    benchmarks: list[str] = field(default_factory=list)
    safety_boundaries: dict[str, Any] = field(default_factory=_default_safety)
    created_at_et: str = field(default_factory=et_now_iso)

    def __post_init__(self) -> None:
        if not self.storage_root and isinstance(self.domain_id, str):
            self.storage_root = f"{_STORAGE_PREFIX}{self.domain_id}"

    # -- validation
    def validate(self) -> DomainManifest:
        def fail(msg: str) -> None:
            raise ManifestValidationError(f"manifest {self.domain_id!r}: {msg}")

        for section in CONTRACT_SECTIONS:
            if not hasattr(self, section):
                fail(f"missing contract section {section!r}")
        if not isinstance(self.domain_id, str) or not _DOMAIN_ID_RE.match(self.domain_id):
            fail("domain_id must be a lowercase slug / dotted path")
        if self.parent is not None:
            if not isinstance(self.parent, str) or not _DOMAIN_ID_RE.match(self.parent):
                fail("parent must be None or a valid domain id")
            if self.parent == self.domain_id:
                fail("parent must not equal domain_id")
        if not isinstance(self.version, str) or not self.version.strip():
            fail("version must be a non-empty string")
        if not isinstance(self.ontology, dict):
            fail("ontology must be a dict")
        for key in ("concepts", "relations"):
            if not isinstance(self.ontology.get(key), list):
                fail(f"ontology.{key} must be a list")
        for name in (
            "shared_capabilities",
            "specialist_capabilities",
            "math_engines",
            "simulators",
            "verification_gates",
            "benchmarks",
        ):
            if not _is_str_list(getattr(self, name)):
                fail(f"{name} must be a list of non-empty strings")
        if not isinstance(self.data_sources, list) or not all(isinstance(d, dict) for d in self.data_sources):
            fail("data_sources must be a list of dicts")
        if not isinstance(self.permissions, DomainPermissions):
            fail("permissions must be DomainPermissions")
        perms = self.permissions
        for flag in ("live_execution", "external_network", "prod_endpoint_access"):
            if not isinstance(getattr(perms, flag), bool):
                fail(f"permissions.{flag} must be bool")
        if not isinstance(perms.allowed_environments, tuple) or not all(
            isinstance(e, str) for e in perms.allowed_environments
        ):
            fail("permissions.allowed_environments must be a tuple of strings")
        valid_envs = {e.value for e in Environment}
        if not set(perms.allowed_environments) <= valid_envs:
            fail(f"permissions.allowed_environments must be within {sorted(valid_envs)}")
        if not isinstance(perms.blocked_endpoints, tuple):
            fail("permissions.blocked_endpoints must be a tuple")
        for hard in HARD_BLOCKED_ENDPOINTS:
            if hard not in perms.blocked_endpoints:
                fail(f"permissions.blocked_endpoints must include {hard!r}")
        if not isinstance(self.portability, dict):
            fail("portability must be a dict")
        if not isinstance(self.contribution_policy, dict):
            fail("contribution_policy must be a dict")
        score = self.contribution_policy.get("min_evidence_score", 0.85)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0.0 <= score <= 1.0:
            fail("contribution_policy.min_evidence_score must be a number in [0, 1]")
        if not isinstance(self.storage_root, str) or not self.storage_root.strip():
            fail("storage_root must be a non-empty string")
        if ".." in self.storage_root.replace("\\", "/").split("/"):
            fail("storage_root must not contain '..' traversal")
        sb = self.safety_boundaries
        if not isinstance(sb, dict):
            fail("safety_boundaries must be a dict")
        if not isinstance(sb.get("research_only"), bool):
            fail("safety_boundaries.research_only must be bool")
        if not isinstance(sb.get("blocked_endpoints"), (list, tuple)):
            fail("safety_boundaries.blocked_endpoints must be a list")
        if not isinstance(sb.get("audit_required"), bool):
            fail("safety_boundaries.audit_required must be bool")
        if not isinstance(self.created_at_et, str) or not self.created_at_et or self.created_at_et.endswith("Z"):
            fail("created_at_et must be an Eastern Time ISO timestamp (no 'Z')")
        return self

    # -- serialisation
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for section in CONTRACT_SECTIONS:
            value = getattr(self, section)
            out[section] = value.to_dict() if isinstance(value, DomainPermissions) else json.loads(
                json.dumps(value, default=_json_default)
            )
        out["created_at_et"] = self.created_at_et
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DomainManifest:
        if not isinstance(data, Mapping):
            raise ManifestValidationError("manifest data must be a mapping")
        required = [s for s in CONTRACT_SECTIONS if s != "storage_root"]
        missing = [s for s in required if s not in data]
        if missing:
            raise ManifestValidationError(f"missing contract sections: {missing}")
        unknown = set(data) - set(CONTRACT_SECTIONS) - {"created_at_et"}
        if unknown:
            raise ManifestValidationError(f"unknown manifest keys: {sorted(unknown)}")
        kwargs = json.loads(json.dumps(dict(data), default=_json_default))
        kwargs["permissions"] = DomainPermissions.from_dict(data["permissions"])
        return cls(**kwargs).validate()

    def content_hash(self) -> str:
        """Digest of the contract content (excludes the creation timestamp)."""
        body = self.to_dict()
        body.pop("created_at_et", None)
        return compute_digest(body)


# --------------------------------------------------------------------------- canonical domains
_CANONICAL_SPEC: tuple[tuple[str, str | None, tuple[str, ...], tuple[str, ...]], ...] = (
    ("finance", None, ("asset", "derivative", "risk", "portfolio"), ("prices", "hedges", "exposes")),
    ("cybersecurity", None, ("threat", "vulnerability", "control", "incident"), ("exploits", "mitigates", "detects")),
    ("biology", None, ("gene", "protein", "pathway", "organism"), ("encodes", "regulates", "interacts_with")),
    ("medicine", "biology", ("disease", "therapy", "biomarker", "trial"), ("treats", "causes", "indicates")),
    ("chemistry", None, ("molecule", "reaction", "catalyst", "bond"), ("reacts_with", "catalyses", "bonds_to")),
    ("physics", None, ("field", "particle", "symmetry", "conservation_law"), ("couples_to", "conserves", "decays_to")),
    ("software", None, ("module", "type", "function", "test"), ("calls", "depends_on", "verifies")),
    ("engineering", None, ("component", "system", "constraint", "tolerance"), ("composes", "constrains", "drives")),
    ("mathematics", None, ("theorem", "structure", "proof", "conjecture"), ("implies", "generalises", "proves")),
    ("robotics", "engineering", ("actuator", "sensor", "policy", "kinematic_chain"), ("senses", "actuates", "plans")),
    ("business", None, ("market", "process", "strategy", "metric"), ("serves", "optimises", "competes_with")),
    ("law", None, ("statute", "precedent", "contract", "obligation"), ("cites", "overrules", "binds")),
    ("economics", None, ("agent", "incentive", "equilibrium", "market_failure"), ("responds_to", "clears", "distorts")),
    ("education", None, ("learner", "curriculum", "assessment", "misconception"), ("teaches", "assesses", "scaffolds")),
    ("history", None, ("event", "source", "actor", "period"), ("precedes", "causes", "attests")),
    ("earth_sciences", None, ("climate", "geology", "ocean", "atmosphere"), ("drives", "erodes", "feeds_back")),
    ("energy", None, ("grid", "generation", "storage", "demand"), ("supplies", "stores", "balances")),
    ("logistics", None, ("route", "inventory", "node", "schedule"), ("ships_to", "stocks", "delays")),
    ("psychology", None, ("cognition", "behavior", "trait", "intervention"), ("predicts", "moderates", "biases")),
    ("ai_research", "software", ("model", "dataset", "objective", "benchmark"), ("trains_on", "optimises", "evaluates")),
)


def _canonical_manifest(domain_id: str, parent: str | None, concepts: tuple[str, ...], relations: tuple[str, ...]) -> DomainManifest:
    return DomainManifest(
        domain_id=domain_id,
        parent=parent,
        version="1.0.0",
        ontology={"concepts": list(concepts), "relations": list(relations)},
        shared_capabilities=["symbolic_reasoning", "numerical_verification", "evidence_tracking"],
        specialist_capabilities=[f"{domain_id}_specialist_reasoning"],
        data_sources=[{"name": f"{domain_id}_offline_corpus", "kind": "offline_corpus", "network": False}],
        math_engines=["exact_arithmetic", "numpy_linear_algebra"],
        simulators=[f"{domain_id}_sandbox_simulator"],
        verification_gates=["independent_replication", "holdout_validation", "reproducibility_check"],
        benchmarks=[f"{domain_id}-bench-v1"],
    ).validate()


CANONICAL_20_DOMAINS: tuple[DomainManifest, ...] = tuple(
    _canonical_manifest(d, p, c, r) for d, p, c, r in _CANONICAL_SPEC
)


# --------------------------------------------------------------------------- horizontal library
@dataclass
class HorizontalCapabilityAsset:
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


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class DomainRegistry:
    """Registry of domain manifests with hierarchy and a bidirectional horizontal library."""

    def __init__(self) -> None:
        self._domains: dict[str, DomainManifest] = {}
        self._assets: dict[str, HorizontalCapabilityAsset] = {}

    @classmethod
    def with_canonical_domains(cls) -> DomainRegistry:
        reg = cls()
        for manifest in CANONICAL_20_DOMAINS:
            reg.register(copy.deepcopy(manifest))
        return reg

    # -- registry
    def register(self, manifest: DomainManifest, *, replace: bool = False) -> DomainManifest:
        manifest.validate()
        did = manifest.domain_id
        if did in self._domains and not replace:
            raise ManifestValidationError(f"domain {did!r} already registered")
        if manifest.parent is not None and manifest.parent not in self._domains:
            raise ManifestValidationError(f"parent {manifest.parent!r} of {did!r} is not registered")
        seen = {did}
        cursor = manifest.parent
        while cursor is not None:
            if cursor in seen:
                raise ManifestValidationError(f"hierarchy cycle detected registering {did!r}")
            seen.add(cursor)
            cursor = self._domains[cursor].parent
        self._domains[did] = manifest
        return manifest

    def get(self, domain_id: str) -> DomainManifest:
        try:
            return self._domains[domain_id]
        except KeyError:
            raise KeyError(f"domain {domain_id!r} is not registered") from None

    def __contains__(self, domain_id: object) -> bool:
        return domain_id in self._domains

    def __len__(self) -> int:
        return len(self._domains)

    def list_domains(self) -> list[str]:
        return list(self._domains)

    def children_of(self, domain_id: str) -> list[str]:
        self.get(domain_id)
        return [d for d, m in self._domains.items() if m.parent == domain_id]

    def ancestors_of(self, domain_id: str) -> list[str]:
        """Ancestors nearest-first (parent, grandparent, ...)."""
        out: list[str] = []
        cursor = self.get(domain_id).parent
        while cursor is not None:
            out.append(cursor)
            cursor = self._domains[cursor].parent
        return out

    def hierarchy_tree(self) -> dict[str, Any]:
        def build(did: str) -> dict[str, Any]:
            return {child: build(child) for child in self.children_of(did)}

        return {d: build(d) for d, m in self._domains.items() if m.parent is None}

    # -- horizontal library
    def publish_to_horizontal_library(
        self,
        source_domain: str,
        capability_id: str,
        title: str,
        summary: str,
        evidence: Mapping[str, Any],
        verification_gate: str,
        asset_type: str = "capability",
    ) -> HorizontalCapabilityAsset:
        if source_domain not in self._domains:
            raise ValidationGateError(f"source domain {source_domain!r} is not registered")
        manifest = self._domains[source_domain]
        policy = manifest.contribution_policy
        if not policy.get("allow_horizontal_publish", True):
            raise ValidationGateError(f"domain {source_domain!r} does not allow horizontal publishing")
        if not isinstance(capability_id, str) or not capability_id.strip():
            raise ValidationGateError("capability_id must be a non-empty string")
        if not isinstance(verification_gate, str) or not verification_gate.strip():
            raise ValidationGateError("verification_gate must be non-empty")
        if verification_gate not in manifest.verification_gates:
            raise ValidationGateError(
                f"verification_gate {verification_gate!r} is not a gate of domain {source_domain!r}"
            )
        if not isinstance(evidence, Mapping):
            raise ValidationGateError("evidence must be a dict")
        if evidence.get("verified") is not True:
            raise ValidationGateError("evidence is not verified (verified must be True)")
        exp = evidence.get("experiment_id")
        if not isinstance(exp, str) or not exp.strip():
            raise ValidationGateError("evidence.experiment_id is required")
        receipt = evidence.get("verification_receipt")
        repro = evidence.get("reproducibility_hash")
        if not any(isinstance(x, str) and x.strip() for x in (receipt, repro)):
            raise ValidationGateError("evidence needs a verification_receipt or reproducibility_hash")
        min_score = policy.get("min_evidence_score", 0.85)
        score = evidence.get("evidence_score")
        if not _is_number(score) or score < min_score:
            raise ValidationGateError(f"evidence_score {score!r} is below the required {min_score}")
        if policy.get("require_independent_verification", True) and evidence.get("independent_validation") is not True:
            raise ValidationGateError("independent_validation is required by the contribution policy")
        evidence_dict = json.loads(json.dumps(dict(evidence), default=_json_default))
        digest = compute_digest(evidence_dict)
        existing = self._assets.get(capability_id)
        if existing is not None:
            if existing.evidence_digest == digest and existing.source_domain == source_domain:
                return existing
            raise ValidationGateError(f"capability {capability_id!r} is already published")
        asset = HorizontalCapabilityAsset(
            capability_id=capability_id,
            source_domain=source_domain,
            title=title,
            summary=summary,
            asset_type=asset_type,
            verification_gate=verification_gate,
            evidence=evidence_dict,
            evidence_digest=digest,
            published_at_et=et_now_iso(),
        )
        self._assets[capability_id] = asset
        return asset

    def pull_from_horizontal_library(self, target_domain: str, capability_id: str) -> HorizontalCapabilityAsset:
        if target_domain not in self._domains:
            raise ValidationGateError(f"target domain {target_domain!r} is not registered")
        try:
            asset = self._assets[capability_id]
        except KeyError:
            raise KeyError(f"capability {capability_id!r} is not published") from None
        if not any(e["domain"] == target_domain for e in asset.adoption_lineage):
            asset.adoption_lineage.append(
                {
                    "domain": target_domain,
                    "adopted_at_et": et_now_iso(),
                    "evidence_digest": asset.evidence_digest,
                }
            )
        return asset

    def list_horizontal_assets(self) -> list[HorizontalCapabilityAsset]:
        return list(self._assets.values())

    def adoption_lineage(self, capability_id: str) -> list[dict[str, str]]:
        try:
            return list(self._assets[capability_id].adoption_lineage)
        except KeyError:
            raise KeyError(f"capability {capability_id!r} is not published") from None


# --------------------------------------------------------------------------- 3D matrix
@dataclass
class MatrixCell:
    horizontal_capability: str
    vertical_domain: str
    environment: Environment
    score: float
    gate_passed: bool
    verification_receipt: str
    live_execution: bool
    explicit_production_opt_in: bool
    metadata: dict[str, Any]
    recorded_at_et: str


class IntelligenceCapabilityMatrix:
    """(horizontal capability x vertical domain x environment) matrix with hard production gating."""

    def __init__(self, registry: DomainRegistry | None = None) -> None:
        self.registry = registry if registry is not None else DomainRegistry.with_canonical_domains()
        self._cells: dict[tuple[str, str, Environment], MatrixCell] = {}

    def register_cell(
        self,
        horizontal_capability: str,
        vertical_domain: str,
        environment: Environment | str,
        *,
        score: float = 0.0,
        gate_passed: bool = False,
        verification_receipt: str = "",
        live_execution: bool = False,
        explicit_production_opt_in: bool = False,
        approval_token: str = "",
        target_endpoint: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MatrixCell:
        assert_endpoint_safe(target_endpoint)  # unconditional, before anything else
        env = environment if isinstance(environment, Environment) else Environment(environment)
        if not isinstance(horizontal_capability, str) or not horizontal_capability.strip():
            raise ValidationGateError("horizontal_capability must be a non-empty string")
        if vertical_domain not in self.registry:
            raise ManifestValidationError(f"vertical_domain {vertical_domain!r} is not registered")
        if not _is_number(score):
            raise ValidationGateError("score must be a finite number")
        if env is Environment.PRODUCTION or live_execution is True:
            self._assert_production_allowed(
                horizontal_capability,
                vertical_domain,
                env,
                live_execution,
                explicit_production_opt_in,
                approval_token,
            )
        cell = MatrixCell(
            horizontal_capability=horizontal_capability,
            vertical_domain=vertical_domain,
            environment=env,
            score=float(score),
            gate_passed=bool(gate_passed),
            verification_receipt=verification_receipt,
            live_execution=bool(live_execution),
            explicit_production_opt_in=bool(explicit_production_opt_in),
            metadata=dict(metadata or {}),
            recorded_at_et=et_now_iso(),
        )
        self._cells[(horizontal_capability, vertical_domain, env)] = cell
        return cell

    def _assert_production_allowed(
        self,
        capability: str,
        domain: str,
        env: Environment,
        live_execution: bool,
        opt_in: bool,
        token: str,
    ) -> None:
        perms = self.registry.get(domain).permissions
        where = f"({capability!r}, {domain!r}, {env.value})"
        if perms.live_execution is not True:
            raise EnvironmentBoundaryError(f"{where}: manifest permissions.live_execution is False")
        if "production" not in perms.allowed_environments:
            raise EnvironmentBoundaryError(f"{where}: 'production' is not in manifest allowed_environments")
        if opt_in is not True:
            raise EnvironmentBoundaryError(f"{where}: explicit_production_opt_in is required")
        if not isinstance(token, str) or not token.strip():
            raise EnvironmentBoundaryError(f"{where}: a non-empty approval_token is required")
        for prior in (Environment.SIMULATION, Environment.RESEARCH):
            if not self.has_passed_gate(capability, domain, prior):
                raise EnvironmentBoundaryError(f"{where}: missing passed {prior.value} gate")

    def get_cell(self, horizontal_capability: str, vertical_domain: str, environment: Environment | str) -> MatrixCell | None:
        env = environment if isinstance(environment, Environment) else Environment(environment)
        return self._cells.get((horizontal_capability, vertical_domain, env))

    def has_passed_gate(self, horizontal_capability: str, vertical_domain: str, environment: Environment | str) -> bool:
        cell = self.get_cell(horizontal_capability, vertical_domain, environment)
        return cell is not None and cell.gate_passed is True

    def slice_by_domain(self, vertical_domain: str) -> list[MatrixCell]:
        return [c for c in self._cells.values() if c.vertical_domain == vertical_domain]

    def slice_by_capability(self, horizontal_capability: str) -> list[MatrixCell]:
        return [c for c in self._cells.values() if c.horizontal_capability == horizontal_capability]

    def slice_by_environment(self, environment: Environment | str) -> list[MatrixCell]:
        env = environment if isinstance(environment, Environment) else Environment(environment)
        return [c for c in self._cells.values() if c.environment is env]

    def to_summary_dict(self) -> dict[str, Any]:
        by_env = {e.value: 0 for e in Environment}
        passed = {e.value: 0 for e in Environment}
        for cell in self._cells.values():
            by_env[cell.environment.value] += 1
            passed[cell.environment.value] += int(cell.gate_passed)
        return {
            "generated_at_et": et_now_iso(),
            "cell_count": len(self._cells),
            "cells_by_environment": by_env,
            "gates_passed_by_environment": passed,
            "capabilities": sorted({c.horizontal_capability for c in self._cells.values()}),
            "domains": sorted({c.vertical_domain for c in self._cells.values()}),
        }


# --------------------------------------------------------------------------- transfer tracker
class TransferMode(str, Enum):
    WITHIN_MODEL = "within_model"
    CROSS_MODEL = "cross_model"
    WITHIN_DOMAIN = "within_domain"
    CROSS_DOMAIN = "cross_domain"


class TransferStatus(str, Enum):
    HYPOTHESIZED = "hypothesized"
    VERIFIED = "verified"
    REJECTED = "rejected"


@dataclass(frozen=True)
class TransferValidationReceipt:
    experiment_id: str
    independent_suite: str
    validation_passed: bool
    baseline_metric: float
    transfer_metric: float
    delta: float
    p_value: float | None
    notes: str
    validated_at_et: str
    digest: str


@dataclass
class TransferRecord:
    transfer_id: str
    mode: TransferMode
    source_domain: str
    target_domain: str
    source_model: str
    target_model: str
    capability_name: str
    hypothesis: str
    mechanism: str
    status: TransferStatus
    created_at_et: str
    validated_at_et: str | None = None
    validation: TransferValidationReceipt | None = None


class CrossDomainTransferTracker:
    """Tracks within/cross model/domain transfer hypotheses; verified only by independent validation."""

    def __init__(self) -> None:
        self._records: dict[str, TransferRecord] = {}

    def propose_transfer(
        self,
        transfer_id: str,
        mode: TransferMode | str,
        source_domain: str,
        target_domain: str,
        source_model: str,
        target_model: str,
        capability_name: str,
        hypothesis: str,
        mechanism: str = "",
    ) -> TransferRecord:
        m = mode if isinstance(mode, TransferMode) else TransferMode(mode)
        if not isinstance(transfer_id, str) or not transfer_id.strip():
            raise ValidationGateError("transfer_id must be a non-empty string")
        if transfer_id in self._records:
            raise ValidationGateError(f"transfer {transfer_id!r} already exists")
        for label, val in (
            ("source_domain", source_domain),
            ("target_domain", target_domain),
            ("source_model", source_model),
            ("target_model", target_model),
            ("capability_name", capability_name),
            ("hypothesis", hypothesis),
        ):
            if not isinstance(val, str) or not val.strip():
                raise ValidationGateError(f"{label} must be a non-empty string")
        checks = {
            TransferMode.WITHIN_MODEL: (source_model == target_model, "source_model must equal target_model"),
            TransferMode.CROSS_MODEL: (source_model != target_model, "source_model must differ from target_model"),
            TransferMode.WITHIN_DOMAIN: (source_domain == target_domain, "source_domain must equal target_domain"),
            TransferMode.CROSS_DOMAIN: (source_domain != target_domain, "source_domain must differ from target_domain"),
        }
        ok, msg = checks[m]
        if not ok:
            raise ValidationGateError(f"mode {m.value}: {msg}")
        record = TransferRecord(
            transfer_id=transfer_id,
            mode=m,
            source_domain=source_domain,
            target_domain=target_domain,
            source_model=source_model,
            target_model=target_model,
            capability_name=capability_name,
            hypothesis=hypothesis,
            mechanism=mechanism,
            status=TransferStatus.HYPOTHESIZED,
            created_at_et=et_now_iso(),
        )
        self._records[transfer_id] = record
        return record

    def record_validation(
        self,
        transfer_id: str,
        *,
        experiment_id: str,
        independent_suite: str,
        validation_passed: bool,
        baseline_metric: float,
        transfer_metric: float,
        p_value: float | None = None,
        notes: str = "",
    ) -> TransferRecord:
        record = self.get(transfer_id)
        if record.status is not TransferStatus.HYPOTHESIZED:
            raise ValidationGateError(f"transfer {transfer_id!r} is already {record.status.value}")
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValidationGateError("experiment_id is required for validation")
        if not isinstance(independent_suite, str) or not independent_suite.strip():
            raise ValidationGateError("independent_suite is required for validation")
        if not _is_number(baseline_metric) or not _is_number(transfer_metric):
            raise ValidationGateError("baseline_metric and transfer_metric must be finite numbers")
        if p_value is not None and (not _is_number(p_value) or not 0.0 <= p_value <= 1.0):
            raise ValidationGateError("p_value must be None or a number in [0, 1]")
        delta = float(transfer_metric) - float(baseline_metric)
        verified = validation_passed is True and delta > 0 and (p_value is None or p_value < 0.05)
        when = et_now_iso()
        body = {
            "transfer_id": transfer_id,
            "experiment_id": experiment_id,
            "independent_suite": independent_suite,
            "validation_passed": bool(validation_passed),
            "baseline_metric": float(baseline_metric),
            "transfer_metric": float(transfer_metric),
            "delta": delta,
            "p_value": p_value,
        }
        record.validation = TransferValidationReceipt(
            experiment_id=experiment_id,
            independent_suite=independent_suite,
            validation_passed=bool(validation_passed),
            baseline_metric=float(baseline_metric),
            transfer_metric=float(transfer_metric),
            delta=delta,
            p_value=p_value,
            notes=notes,
            validated_at_et=when,
            digest=compute_digest(body),
        )
        record.validated_at_et = when
        record.status = TransferStatus.VERIFIED if verified else TransferStatus.REJECTED
        return record

    def get(self, transfer_id: str) -> TransferRecord:
        try:
            return self._records[transfer_id]
        except KeyError:
            raise KeyError(f"transfer {transfer_id!r} not found") from None

    def list_by_mode(self, mode: TransferMode | str) -> list[TransferRecord]:
        m = mode if isinstance(mode, TransferMode) else TransferMode(mode)
        return [r for r in self._records.values() if r.mode is m]

    def list_by_status(self, status: TransferStatus | str) -> list[TransferRecord]:
        s = status if isinstance(status, TransferStatus) else TransferStatus(status)
        return [r for r in self._records.values() if r.status is s]

    def verified_transfers(self) -> list[TransferRecord]:
        return self.list_by_status(TransferStatus.VERIFIED)

    def summary(self) -> dict[str, Any]:
        return {
            "generated_at_et": et_now_iso(),
            "total": len(self._records),
            "by_status": {s.value: len(self.list_by_status(s)) for s in TransferStatus},
            "by_mode": {m.value: len(self.list_by_mode(m)) for m in TransferMode},
        }
