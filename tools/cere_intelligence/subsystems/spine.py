"""CERE Portable Intelligence Spine.

The spine is the shared contract every ``cere/*`` subsystem exports into:

* Eastern Time helpers (every timestamp we emit is ``America/New_York`` with an
  explicit ``-05:00`` / ``-04:00`` offset, never UTC ``Z``).
* A fail-closed guard that refuses to touch the production GPU 1 endpoint
  (``:18307`` / ``cere-t4.service``) or the live perf-baseline telemetry file.
* The 5 intelligence layers and 20 intelligence families, plus the canonical
  family -> layer mapping.
* The unified :class:`PortableIntelligenceAsset` ABI and the
  :class:`UniversalIntelligenceRegistry` that stores such assets.
* :class:`ModelIntelligenceFingerprint` (20 families x 12 metrics) and the greedy
  marginal-gain donor comparison.
* The 8-stage :class:`CommonExtractionEngine` with explicit epistemic ceilings:
  static analysis can never prove causality, behavioural probing can never prove
  causality, and only live causal intervention + verification can promote an asset
  to ``causally_verified``.

Only ``numpy``-free stdlib is used here; subsystems add ``numpy`` on top.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import types
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import unquote, urlparse
from zoneinfo import ZoneInfo

SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Eastern Time helpers
# ---------------------------------------------------------------------------

ET_ZONE = ZoneInfo("America/New_York")


def now_et_iso() -> str:
    """Current Eastern Time as ISO-8601 with its numeric offset (-05:00 / -04:00)."""
    return datetime.now(ET_ZONE).isoformat(timespec="seconds")


def ensure_et_timestamp(ts: str) -> str:
    """Validate that ``ts`` is an ISO-8601 timestamp carrying the correct ET offset.

    Rejects naive timestamps, ``Z`` / ``+00:00`` (UTC) and any offset that is not the
    America/New_York offset in force at that instant. Returns ``ts`` unchanged.
    """
    if not isinstance(ts, str) or not ts:
        raise ValueError("timestamp must be a non-empty ISO-8601 string")
    if ts.endswith(("Z", "z")):
        raise ValueError(f"UTC 'Z' timestamps are forbidden; use Eastern Time: {ts!r}")
    try:
        parsed = datetime.fromisoformat(ts)
    except ValueError as exc:
        raise ValueError(f"not an ISO-8601 timestamp: {ts!r}") from exc
    offset = parsed.utcoffset()
    if parsed.tzinfo is None or offset is None:
        raise ValueError(f"timestamp has no UTC offset (naive): {ts!r}")
    expected = parsed.astimezone(ET_ZONE).utcoffset()
    if offset != expected:
        raise ValueError(
            f"timestamp offset {offset} is not the America/New_York offset {expected}: {ts!r}"
        )
    return ts


# ---------------------------------------------------------------------------
# Canonical JSON / hashing helpers
# ---------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    if isinstance(obj, Path):
        return str(obj)
    item = getattr(obj, "item", None)  # numpy scalars
    if callable(item) and getattr(obj, "shape", None) == ():
        return item()
    tolist = getattr(obj, "tolist", None)  # numpy arrays
    if callable(tolist):
        return tolist()
    raise TypeError(f"not canonically serialisable: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, ASCII, NaN/Inf rejected."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=_json_default,
    )


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_asset_id(prefix: str, payload: Any) -> str:
    """Deterministic asset id ``<prefix>-<12 hex of payload digest>``."""
    return f"{prefix}-{sha256_hex(canonical_json(payload))[:12]}"


# ---------------------------------------------------------------------------
# Fail-closed production endpoint / telemetry guard
# ---------------------------------------------------------------------------

PROD_PORT = 18307
BLOCKED_PROD_IDENTIFIERS: tuple[str, ...] = ("cere-t4.service", "axon_tools_perf_baseline.json")


class ProdEndpointBlockedError(PermissionError):
    """Raised whenever production GPU 1 (``:18307``) or its telemetry is referenced."""


# Strict form used for endpoints: any standalone 18307 token (leading zeros tolerated).
_PORT_TOKEN_RE = re.compile(r"(?<![0-9A-Za-z.])0*%d(?![0-9A-Za-z])" % PROD_PORT)
# Metadata strings are free text, so only port-shaped references are blocked.
_PORT_CONTEXT_RE = re.compile(r"(?::|\bport\b[\s=:#]*)0*%d(?![0-9A-Za-z])" % PROD_PORT, re.IGNORECASE)
_ENDPOINT_KEY_HINTS = ("port", "endpoint", "url", "host", "addr", "uri", "listen")


def _blocked_identifier(text: str) -> str | None:
    lowered = text.lower()
    for ident in BLOCKED_PROD_IDENTIFIERS:
        if ident in lowered:
            return ident
    return None


def _string_hits_prod_endpoint(text: str) -> bool:
    candidates = {text, unquote(text)}
    for cand in candidates:
        if _blocked_identifier(cand):
            return True
        if _PORT_TOKEN_RE.search(cand):
            return True
        try:
            parsed = urlparse(cand if "://" in cand else f"//{cand}")
            if parsed.port == PROD_PORT:
                return True
        except ValueError:
            pass
    return False


def assert_not_prod_endpoint(endpoint: str | int | None) -> None:
    """Raise :class:`ProdEndpointBlockedError` if ``endpoint`` references prod GPU 1.

    Blocks URLs, ``host:port``, IPv6 ``[::1]:18307``, bare ``:18307``, the integer
    ``18307``, ``cere-t4.service`` and anything naming ``axon_tools_perf_baseline.json``.
    ``None`` is allowed (no endpoint).
    """
    if endpoint is None:
        return
    if isinstance(endpoint, bool):
        raise TypeError("endpoint must be str, int or None")
    if isinstance(endpoint, int):
        if endpoint == PROD_PORT:
            raise ProdEndpointBlockedError(f"port {PROD_PORT} is production GPU 1 and is blocked")
        return
    if isinstance(endpoint, Path):
        endpoint = str(endpoint)
    if not isinstance(endpoint, str):
        raise TypeError("endpoint must be str, int or None")
    if _string_hits_prod_endpoint(endpoint):
        raise ProdEndpointBlockedError(f"endpoint references blocked production target: {endpoint!r}")


def assert_safe_metadata(obj: Any, _path: str = "$", _depth: int = 0) -> None:
    """Recursively scan metadata/provenance for blocked production references."""
    if _depth > 64:
        raise ValueError("metadata nesting too deep to scan safely")
    if obj is None or isinstance(obj, (bool, float)):
        return
    if isinstance(obj, Enum):
        obj = obj.value
    if isinstance(obj, Path):
        obj = str(obj)
    if isinstance(obj, str):
        stripped = obj.strip()
        if (
            _blocked_identifier(obj)
            or _PORT_CONTEXT_RE.search(obj)
            or _PORT_TOKEN_RE.fullmatch(stripped)
            or _string_hits_prod_endpoint(stripped) and ("://" in stripped or stripped.startswith("["))
        ):
            raise ProdEndpointBlockedError(f"metadata at {_path} references blocked production target")
        return
    if isinstance(obj, int):
        return  # ints are only blocked under endpoint-like keys (handled by the parent)
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_text = str(key)
            assert_safe_metadata(key_text, f"{_path}.<key:{key_text[:24]}>", _depth + 1)
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and value == PROD_PORT
                and any(hint in key_text.lower() for hint in _ENDPOINT_KEY_HINTS)
            ):
                raise ProdEndpointBlockedError(f"metadata at {_path}.{key_text} names port {PROD_PORT}")
            assert_safe_metadata(value, f"{_path}.{key_text}", _depth + 1)
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for idx, value in enumerate(obj):
            assert_safe_metadata(value, f"{_path}[{idx}]", _depth + 1)
        return
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return  # numeric arrays carry no endpoint text
    raise TypeError(f"unsupported metadata type at {_path}: {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Layers and families
# ---------------------------------------------------------------------------


class IntelligenceLayer(str, Enum):
    knowledge = "knowledge"
    computation = "computation"
    cognition = "cognition"
    control = "control"
    learning = "learning"


class IntelligenceFamily(str, Enum):
    conceptual = "conceptual"
    semantic = "semantic"
    representation = "representation"
    multimodal = "multimodal"
    knowledge = "knowledge"
    procedural = "procedural"
    experiential = "experiential"
    mathematical = "mathematical"
    reasoning = "reasoning"
    world_modeling = "world_modeling"
    spatiotemporal = "spatiotemporal"
    abstraction = "abstraction"
    intuition = "intuition"
    creativity = "creativity"
    learning = "learning"
    social = "social"
    metacognition = "metacognition"
    internal_control = "internal_control"
    evaluation = "evaluation"
    alignment = "alignment"


INTELLIGENCE_LAYERS: tuple[str, ...] = tuple(layer.value for layer in IntelligenceLayer)
INTELLIGENCE_FAMILIES: tuple[str, ...] = tuple(fam.value for fam in IntelligenceFamily)

FAMILY_TO_LAYER: Mapping[str, str] = types.MappingProxyType(
    {
        "conceptual": "knowledge",
        "semantic": "knowledge",
        "representation": "knowledge",
        "multimodal": "knowledge",
        "knowledge": "knowledge",
        "procedural": "computation",
        "mathematical": "computation",
        "reasoning": "cognition",
        "world_modeling": "cognition",
        "spatiotemporal": "cognition",
        "abstraction": "cognition",
        "intuition": "cognition",
        "creativity": "cognition",
        "social": "cognition",
        "metacognition": "control",
        "internal_control": "control",
        "evaluation": "control",
        "alignment": "control",
        "experiential": "learning",
        "learning": "learning",
    }
)


# ---------------------------------------------------------------------------
# Unified Portable Asset ABI
# ---------------------------------------------------------------------------


class PortabilityTier(str, Enum):
    universal = "universal"
    adapted = "adapted"
    neural = "neural"


class CausalEvidenceStatus(str, Enum):
    static_clue = "static_clue"
    behavioral_observed = "behavioral_observed"
    causally_verified = "causally_verified"
    rejected = "rejected"


class AssetIntegrityError(ValueError):
    """The recorded SHA-256 digest does not match the asset's canonical content."""


class RejectedAssetError(ValueError):
    """A ``rejected`` asset was offered to a registry without ``allow_rejected=True``."""


def _unit_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {value}")
    return value


@dataclass
class PortableIntelligenceAsset:
    asset_id: str
    family: IntelligenceFamily | str
    layer: IntelligenceLayer | str
    name: str
    version: str
    portability: PortabilityTier | str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    preconditions: list[str]
    donor_provenance: dict[str, Any]
    causal_evidence_status: CausalEvidenceStatus | str
    transfer_score: float
    compute_cost_usd: float
    sha256_digest: str = ""
    created_at_et: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr in ("asset_id", "name", "version"):
            value = getattr(self, attr)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{attr} must be a non-empty string")
        self.family = IntelligenceFamily(self.family)
        self.layer = IntelligenceLayer(self.layer)
        if FAMILY_TO_LAYER[self.family.value] != self.layer.value:
            raise ValueError(
                f"family {self.family.value!r} belongs to layer "
                f"{FAMILY_TO_LAYER[self.family.value]!r}, not {self.layer.value!r}"
            )
        self.portability = PortabilityTier(self.portability)
        self.causal_evidence_status = CausalEvidenceStatus(self.causal_evidence_status)
        self.transfer_score = _unit_float(self.transfer_score, "transfer_score")
        if isinstance(self.compute_cost_usd, bool) or not isinstance(self.compute_cost_usd, (int, float)):
            raise TypeError("compute_cost_usd must be a real number")
        self.compute_cost_usd = float(self.compute_cost_usd)
        if not math.isfinite(self.compute_cost_usd) or self.compute_cost_usd < 0.0:
            raise ValueError("compute_cost_usd must be finite and >= 0")
        if not isinstance(self.input_schema, dict) or not isinstance(self.output_schema, dict):
            raise TypeError("input_schema and output_schema must be dicts")
        if isinstance(self.preconditions, (tuple, set, frozenset)):
            self.preconditions = sorted(self.preconditions) if not isinstance(self.preconditions, tuple) else list(self.preconditions)
        if not isinstance(self.preconditions, list) or not all(isinstance(p, str) for p in self.preconditions):
            raise TypeError("preconditions must be a list of strings")
        if not isinstance(self.donor_provenance, dict):
            raise TypeError("donor_provenance must be a dict")
        if not isinstance(self.payload, dict):
            raise TypeError("payload must be a dict")
        assert_safe_metadata(self.donor_provenance, "$.donor_provenance")
        assert_safe_metadata(self.payload, "$.payload")
        assert_safe_metadata([self.asset_id, self.name, self.version, self.input_schema, self.output_schema, self.preconditions], "$.asset")
        self.created_at_et = ensure_et_timestamp(self.created_at_et) if self.created_at_et else now_et_iso()
        if not self.sha256_digest:
            self.sha256_digest = self.compute_sha256()

    def _semantic_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "family": IntelligenceFamily(self.family).value,
            "layer": IntelligenceLayer(self.layer).value,
            "name": self.name,
            "version": self.version,
            "portability": PortabilityTier(self.portability).value,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "preconditions": list(self.preconditions),
            "donor_provenance": self.donor_provenance,
            "causal_evidence_status": CausalEvidenceStatus(self.causal_evidence_status).value,
            "transfer_score": float(self.transfer_score),
            "compute_cost_usd": float(self.compute_cost_usd),
            "payload": self.payload,
        }

    def compute_sha256(self) -> str:
        """Canonical SHA-256 over every semantic field (not the digest or timestamp)."""
        return sha256_hex(canonical_json(self._semantic_dict()))

    def verify_integrity(self) -> bool:
        try:
            return self.sha256_digest == self.compute_sha256()
        except (TypeError, ValueError):
            return False

    def to_dict(self) -> dict[str, Any]:
        data = copy.deepcopy(self._semantic_dict())
        data["sha256_digest"] = self.sha256_digest
        data["created_at_et"] = self.created_at_et
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, verify: bool = True) -> "PortableIntelligenceAsset":
        required = {
            "asset_id", "family", "layer", "name", "version", "portability", "input_schema",
            "output_schema", "preconditions", "donor_provenance", "causal_evidence_status",
            "transfer_score", "compute_cost_usd",
        }
        missing = sorted(required - set(data))
        if missing:
            raise ValueError(f"asset dict missing fields: {missing}")
        if verify and not data.get("sha256_digest"):
            raise AssetIntegrityError("asset dict carries no sha256_digest to verify")
        asset = cls(
            asset_id=data["asset_id"],
            family=data["family"],
            layer=data["layer"],
            name=data["name"],
            version=data["version"],
            portability=data["portability"],
            input_schema=copy.deepcopy(dict(data["input_schema"])),
            output_schema=copy.deepcopy(dict(data["output_schema"])),
            preconditions=list(data["preconditions"]),
            donor_provenance=copy.deepcopy(dict(data["donor_provenance"])),
            causal_evidence_status=data["causal_evidence_status"],
            transfer_score=data["transfer_score"],
            compute_cost_usd=data["compute_cost_usd"],
            sha256_digest=data.get("sha256_digest", ""),
            created_at_et=data.get("created_at_et", ""),
            payload=copy.deepcopy(dict(data.get("payload", {}))),
        )
        if verify and not asset.verify_integrity():
            raise AssetIntegrityError(f"sha256 mismatch for asset {asset.asset_id!r}")
        return asset


def build_asset(
    *,
    family: IntelligenceFamily | str,
    name: str,
    payload: dict[str, Any],
    asset_id: str | None = None,
    version: str = "1.0.0",
    portability: PortabilityTier | str = PortabilityTier.adapted,
    causal_evidence_status: CausalEvidenceStatus | str = CausalEvidenceStatus.static_clue,
    transfer_score: float = 0.0,
    compute_cost_usd: float = 0.0,
    donor_provenance: dict[str, Any] | None = None,
    input_schema: dict[str, Any] | None = None,
    output_schema: dict[str, Any] | None = None,
    preconditions: Sequence[str] | None = None,
) -> PortableIntelligenceAsset:
    """Shared constructor used by every subsystem exporter (layer derived from family)."""
    fam = IntelligenceFamily(family)
    return PortableIntelligenceAsset(
        asset_id=asset_id or stable_asset_id(f"cere-{fam.value}", {"name": name, "payload": payload}),
        family=fam,
        layer=FAMILY_TO_LAYER[fam.value],
        name=name,
        version=version,
        portability=portability,
        input_schema=dict(input_schema or {}),
        output_schema=dict(output_schema or {}),
        preconditions=list(preconditions or []),
        donor_provenance=dict(donor_provenance or {}),
        causal_evidence_status=causal_evidence_status,
        transfer_score=transfer_score,
        compute_cost_usd=compute_cost_usd,
        payload=payload,
    )


class _HybridLoader:
    """Descriptor: ``Registry.load_json(p)`` builds a new registry; ``reg.load_json(p)`` reloads in place."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self._func = func
        self.__doc__ = func.__doc__

    def __get__(self, obj: Any, cls: type | None = None) -> Callable[..., Any]:
        target = obj if obj is not None else cls()  # type: ignore[misc]
        return types.MethodType(self._func, target)


class UniversalIntelligenceRegistry:
    """Integrity-checked store of :class:`PortableIntelligenceAsset` objects."""

    def __init__(self) -> None:
        self._assets: dict[str, PortableIntelligenceAsset] = {}

    def __len__(self) -> int:
        return len(self._assets)

    def __contains__(self, asset_id: object) -> bool:
        return asset_id in self._assets

    def register(
        self,
        asset: PortableIntelligenceAsset,
        *,
        allow_rejected: bool = False,
        endpoint: str | int | None = None,
    ) -> str:
        assert_not_prod_endpoint(endpoint)
        if not isinstance(asset, PortableIntelligenceAsset):
            raise TypeError("register() requires a PortableIntelligenceAsset")
        assert_safe_metadata(asset.to_dict(), "$.asset")
        if not asset.verify_integrity():
            raise AssetIntegrityError(f"refusing to register asset with bad digest: {asset.asset_id!r}")
        if asset.causal_evidence_status == CausalEvidenceStatus.rejected and not allow_rejected:
            raise RejectedAssetError(f"asset {asset.asset_id!r} is rejected; pass allow_rejected=True to store it")
        existing = self._assets.get(asset.asset_id)
        if existing is not None and existing.sha256_digest != asset.sha256_digest:
            raise ValueError(f"asset_id {asset.asset_id!r} already registered with different content")
        if existing is None:
            self._assets[asset.asset_id] = copy.deepcopy(asset)
        return asset.asset_id

    def get(self, asset_id: str) -> PortableIntelligenceAsset:
        try:
            return self._assets[asset_id]
        except KeyError:
            raise KeyError(f"unknown asset_id {asset_id!r}") from None

    def list_assets(self) -> list[PortableIntelligenceAsset]:
        return [self._assets[key] for key in sorted(self._assets)]

    def query(
        self,
        family: IntelligenceFamily | str | None = None,
        layer: IntelligenceLayer | str | None = None,
        portability: PortabilityTier | str | None = None,
        causal_evidence_status: CausalEvidenceStatus | str | None = None,
        min_transfer_score: float | None = None,
    ) -> list[PortableIntelligenceAsset]:
        fam = IntelligenceFamily(family) if family is not None else None
        lay = IntelligenceLayer(layer) if layer is not None else None
        por = PortabilityTier(portability) if portability is not None else None
        sta = CausalEvidenceStatus(causal_evidence_status) if causal_evidence_status is not None else None
        out = []
        for asset in self.list_assets():
            if fam is not None and asset.family != fam:
                continue
            if lay is not None and asset.layer != lay:
                continue
            if por is not None and asset.portability != por:
                continue
            if sta is not None and asset.causal_evidence_status != sta:
                continue
            if min_transfer_score is not None and asset.transfer_score < min_transfer_score:
                continue
            out.append(asset)
        return out

    def registry_digest(self) -> str:
        digests = sorted(asset.sha256_digest for asset in self._assets.values())
        return sha256_hex(canonical_json(digests))

    def summary(self) -> dict[str, Any]:
        def count(attr: str) -> dict[str, int]:
            tally: dict[str, int] = {}
            for asset in self._assets.values():
                key = getattr(asset, attr).value
                tally[key] = tally.get(key, 0) + 1
            return dict(sorted(tally.items()))

        return {
            "schema_version": SCHEMA_VERSION,
            "asset_count": len(self._assets),
            "by_family": count("family"),
            "by_layer": count("layer"),
            "by_portability": count("portability"),
            "by_evidence": count("causal_evidence_status"),
            "registry_digest": self.registry_digest(),
            "generated_at_et": now_et_iso(),
        }

    def save_json(self, path: str | Path) -> Path:
        path = Path(path)
        assert_not_prod_endpoint(str(path))
        doc = {
            "schema_version": SCHEMA_VERSION,
            "saved_at_et": now_et_iso(),
            "registry_digest": self.registry_digest(),
            "assets": [asset.to_dict() for asset in self.list_assets()],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return path

    @_HybridLoader
    def load_json(self, path: str | Path) -> "UniversalIntelligenceRegistry":
        """Load a saved registry; fails closed on tampering or blocked prod metadata."""
        path = Path(path)
        assert_not_prod_endpoint(str(path))
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported registry file")
        assert_safe_metadata(doc, "$.registry_file")
        staged = UniversalIntelligenceRegistry()
        for item in doc.get("assets", []):
            asset = PortableIntelligenceAsset.from_dict(item, verify=True)
            staged.register(asset, allow_rejected=True)
        if staged.registry_digest() != doc.get("registry_digest"):
            raise AssetIntegrityError("registry_digest mismatch: file was tampered with")
        self._assets = staged._assets
        return self


# ---------------------------------------------------------------------------
# Model Intelligence Fingerprint
# ---------------------------------------------------------------------------

_FRACTION_METRICS = (
    "capability_strength",
    "unique_contribution",
    "extractability",
    "compressibility",
    "transferability",
    "cross_model_generalization",
    "asset_compatibility",
    "interference_risk",
)
PROFILE_METRICS: tuple[str, ...] = (
    "capability_strength",
    "unique_contribution",
    "candidate_weight_localization",
    "causal_evidence",
    "extractability",
    "compressibility",
    "transferability",
    "runtime_cost",
    "cross_model_generalization",
    "asset_compatibility",
    "known_limitations",
    "interference_risk",
)

_EVIDENCE_FACTOR = {
    CausalEvidenceStatus.causally_verified: 1.0,
    CausalEvidenceStatus.behavioral_observed: 0.8,
    CausalEvidenceStatus.static_clue: 0.5,
    CausalEvidenceStatus.rejected: 0.0,
}
_EVIDENCE_RANK = {
    CausalEvidenceStatus.static_clue: 1,
    CausalEvidenceStatus.behavioral_observed: 2,
    CausalEvidenceStatus.causally_verified: 3,
}


@dataclass
class DimensionProfile:
    capability_strength: float
    unique_contribution: float
    candidate_weight_localization: dict[str, Any]
    causal_evidence: CausalEvidenceStatus | str
    extractability: float
    compressibility: float
    transferability: float
    runtime_cost: float
    cross_model_generalization: float
    asset_compatibility: float
    known_limitations: list[str]
    interference_risk: float

    def __post_init__(self) -> None:
        for name in _FRACTION_METRICS:
            setattr(self, name, _unit_float(getattr(self, name), name))
        if isinstance(self.runtime_cost, bool) or not isinstance(self.runtime_cost, (int, float)):
            raise TypeError("runtime_cost must be a real number")
        self.runtime_cost = float(self.runtime_cost)
        if not math.isfinite(self.runtime_cost) or self.runtime_cost < 0.0:
            raise ValueError("runtime_cost must be finite and >= 0")
        self.causal_evidence = CausalEvidenceStatus(self.causal_evidence)
        if not isinstance(self.candidate_weight_localization, dict):
            raise TypeError("candidate_weight_localization must be a dict")
        if not isinstance(self.known_limitations, list) or not all(isinstance(x, str) for x in self.known_limitations):
            raise TypeError("known_limitations must be a list of strings")
        assert_safe_metadata(self.candidate_weight_localization, "$.candidate_weight_localization")
        assert_safe_metadata(self.known_limitations, "$.known_limitations")

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_strength": self.capability_strength,
            "unique_contribution": self.unique_contribution,
            "candidate_weight_localization": copy.deepcopy(self.candidate_weight_localization),
            "causal_evidence": CausalEvidenceStatus(self.causal_evidence).value,
            "extractability": self.extractability,
            "compressibility": self.compressibility,
            "transferability": self.transferability,
            "runtime_cost": self.runtime_cost,
            "cross_model_generalization": self.cross_model_generalization,
            "asset_compatibility": self.asset_compatibility,
            "known_limitations": list(self.known_limitations),
            "interference_risk": self.interference_risk,
        }

    @property
    def extraction_weight(self) -> float:
        """Fraction of a capability gain we can expect to harvest safely."""
        evidence = _EVIDENCE_FACTOR[CausalEvidenceStatus(self.causal_evidence)]
        return self.extractability * self.transferability * (1.0 - self.interference_risk) * evidence


_DEFAULT_METRICS: dict[str, Any] = {
    "extractability": 0.5,
    "compressibility": 0.5,
    "transferability": 0.5,
    "runtime_cost": 0.0,
    "cross_model_generalization": 0.5,
    "asset_compatibility": 0.5,
    "interference_risk": 0.1,
    "causal_evidence": CausalEvidenceStatus.static_clue,
}


@dataclass
class ModelIntelligenceFingerprint:
    model_id: str
    architecture: str
    parameter_count_b: float
    profiles: dict[str, DimensionProfile]
    profiled_at_et: str = ""
    sha256_digest: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if isinstance(self.parameter_count_b, bool) or not isinstance(self.parameter_count_b, (int, float)):
            raise TypeError("parameter_count_b must be a real number")
        self.parameter_count_b = float(self.parameter_count_b)
        if not math.isfinite(self.parameter_count_b) or self.parameter_count_b <= 0:
            raise ValueError("parameter_count_b must be finite and > 0")
        normalized: dict[str, DimensionProfile] = {}
        for key, profile in dict(self.profiles).items():
            fam = IntelligenceFamily(key).value
            if not isinstance(profile, DimensionProfile):
                raise TypeError(f"profile for {fam!r} must be a DimensionProfile")
            normalized[fam] = profile
        missing = [f for f in INTELLIGENCE_FAMILIES if f not in normalized]
        if missing:
            raise ValueError(f"fingerprint must cover all 20 families; missing {missing}")
        self.profiles = {fam: normalized[fam] for fam in INTELLIGENCE_FAMILIES}
        self.profiled_at_et = ensure_et_timestamp(self.profiled_at_et) if self.profiled_at_et else now_et_iso()
        assert_safe_metadata([self.model_id, self.architecture], "$.fingerprint")
        if not self.sha256_digest:
            self.sha256_digest = self.compute_sha256()

    @classmethod
    def from_scores(
        cls,
        model_id: str,
        architecture: str,
        parameter_count_b: float,
        scores: Mapping[str, float | Mapping[str, Any]],
        *,
        defaults: Mapping[str, Any] | None = None,
        default_strength: float | None = None,
    ) -> "ModelIntelligenceFingerprint":
        """Build a fingerprint from ``{family: strength | {metric: value}}``.

        Unspecified metrics take ``defaults`` (or the module defaults); every one of the
        20 families must be given unless ``default_strength`` fills the gaps.
        """
        base = dict(_DEFAULT_METRICS)
        base.update(defaults or {})
        unknown_base = set(base) - set(PROFILE_METRICS)
        if unknown_base:
            raise ValueError(f"unknown metrics in defaults: {sorted(unknown_base)}")
        entries = {IntelligenceFamily(k).value: v for k, v in scores.items()}
        profiles: dict[str, DimensionProfile] = {}
        for fam in INTELLIGENCE_FAMILIES:
            if fam not in entries:
                if default_strength is None:
                    raise ValueError(f"missing family {fam!r} (all 20 families are required)")
                spec: Mapping[str, Any] = {"capability_strength": default_strength}
            elif isinstance(entries[fam], Mapping):
                spec = entries[fam]  # type: ignore[assignment]
            else:
                spec = {"capability_strength": entries[fam]}
            unknown = set(spec) - set(PROFILE_METRICS)
            if unknown:
                raise ValueError(f"unknown metrics for {fam!r}: {sorted(unknown)}")
            if "capability_strength" not in spec:
                raise ValueError(f"{fam!r} needs capability_strength")
            merged: dict[str, Any] = dict(base)
            merged["unique_contribution"] = spec["capability_strength"]
            merged.setdefault("candidate_weight_localization", {})
            merged.setdefault("known_limitations", [])
            merged.update(spec)
            merged["candidate_weight_localization"] = dict(merged.get("candidate_weight_localization") or {})
            merged["known_limitations"] = list(merged.get("known_limitations") or [])
            profiles[fam] = DimensionProfile(**merged)
        return cls(model_id, architecture, parameter_count_b, profiles)

    def _semantic_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "parameter_count_b": self.parameter_count_b,
            "profiles": {fam: self.profiles[fam].to_dict() for fam in INTELLIGENCE_FAMILIES},
        }

    def compute_sha256(self) -> str:
        return sha256_hex(canonical_json(self._semantic_dict()))

    def verify_integrity(self) -> bool:
        return self.sha256_digest == self.compute_sha256()

    def to_dict(self) -> dict[str, Any]:
        data = self._semantic_dict()
        data["profiled_at_et"] = self.profiled_at_et
        data["sha256_digest"] = self.sha256_digest
        return data

    def layer_averages(self) -> dict[str, float]:
        """Mean ``capability_strength`` per intelligence layer."""
        out: dict[str, float] = {}
        for layer in INTELLIGENCE_LAYERS:
            fams = [f for f in INTELLIGENCE_FAMILIES if FAMILY_TO_LAYER[f] == layer]
            out[layer] = sum(self.profiles[f].capability_strength for f in fams) / len(fams)
        return out

    def extraction_priority(self) -> list[tuple[str, float]]:
        """Families ranked by ``strength x extraction_weight`` (best first, name tie-break)."""
        scored = [
            (fam, self.profiles[fam].capability_strength * self.profiles[fam].extraction_weight)
            for fam in INTELLIGENCE_FAMILIES
        ]
        return sorted(scored, key=lambda item: (-item[1], item[0]))


@dataclass(frozen=True)
class DonorGain:
    model_id: str
    standalone_gain: float
    standalone_value: float
    marginal_gain: float
    marginal_value: float
    acquisition_rank: int
    families_improved: tuple[str, ...]
    runtime_cost: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "standalone_gain": self.standalone_gain,
            "standalone_value": self.standalone_value,
            "marginal_gain": self.marginal_gain,
            "marginal_value": self.marginal_value,
            "acquisition_rank": self.acquisition_rank,
            "families_improved": list(self.families_improved),
            "runtime_cost": self.runtime_cost,
        }


@dataclass(frozen=True)
class DonorComparisonReport:
    target_id: str
    gains: dict[str, DonorGain]
    acquisition_order: tuple[str, ...]
    best_donor_by_family: dict[str, str | None]
    best_gain_by_family: dict[str, float]
    frontier: dict[str, float]
    total_frontier_gain: float
    generated_at_et: str
    sha256_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "gains": {k: v.to_dict() for k, v in self.gains.items()},
            "acquisition_order": list(self.acquisition_order),
            "best_donor_by_family": dict(self.best_donor_by_family),
            "best_gain_by_family": dict(self.best_gain_by_family),
            "frontier": dict(self.frontier),
            "total_frontier_gain": self.total_frontier_gain,
            "generated_at_et": self.generated_at_et,
            "sha256_digest": self.sha256_digest,
        }


def _gain_vs(donor: ModelIntelligenceFingerprint, base: Mapping[str, float]) -> tuple[float, float, tuple[str, ...]]:
    raw = 0.0
    value = 0.0
    improved: list[str] = []
    for fam in INTELLIGENCE_FAMILIES:
        delta = donor.profiles[fam].capability_strength - base[fam]
        if delta > 1e-12:
            raw += delta
            value += delta * donor.profiles[fam].extraction_weight
            improved.append(fam)
    return raw, value, tuple(improved)


def compare_donor_fingerprints(
    target: ModelIntelligenceFingerprint, donors: Sequence[ModelIntelligenceFingerprint]
) -> DonorComparisonReport:
    """Standalone gain plus greedy marginal unique-intelligence gain per donor.

    The running frontier (per-family max over the target and every already-acquired donor)
    is updated after each greedy pick, so a donor that merely duplicates an acquired donor
    gets ~0 marginal gain while a complementary donor keeps a large one.
    """
    ids = [d.model_id for d in donors]
    if len(set(ids)) != len(ids):
        raise ValueError("donor model_ids must be unique")
    if target.model_id in ids:
        raise ValueError("target must not appear among the donors")
    base = {f: target.profiles[f].capability_strength for f in INTELLIGENCE_FAMILIES}
    frontier = dict(base)
    standalone = {d.model_id: _gain_vs(d, base) for d in donors}

    best_donor: dict[str, str | None] = {}
    best_gain: dict[str, float] = {}
    for fam in INTELLIGENCE_FAMILIES:
        winner: str | None = None
        top = base[fam]
        for donor in sorted(donors, key=lambda d: d.model_id):
            strength = donor.profiles[fam].capability_strength
            if strength > top + 1e-12:
                winner, top = donor.model_id, strength
        best_donor[fam] = winner
        best_gain[fam] = top - base[fam]

    remaining = {d.model_id: d for d in donors}
    gains: dict[str, DonorGain] = {}
    order: list[str] = []
    while remaining:
        scored = []
        for model_id, donor in remaining.items():
            raw, value, improved = _gain_vs(donor, frontier)
            scored.append((-value, -raw, model_id, raw, value, improved))
        scored.sort(key=lambda item: item[:3])
        _, _, model_id, raw, value, improved = scored[0]
        donor = remaining.pop(model_id)
        s_raw, s_val, _ = standalone[model_id]
        gains[model_id] = DonorGain(
            model_id=model_id,
            standalone_gain=s_raw,
            standalone_value=s_val,
            marginal_gain=raw,
            marginal_value=value,
            acquisition_rank=len(order) + 1,
            families_improved=improved,
            runtime_cost=sum(p.runtime_cost for p in donor.profiles.values()),
        )
        order.append(model_id)
        for fam in INTELLIGENCE_FAMILIES:
            frontier[fam] = max(frontier[fam], donor.profiles[fam].capability_strength)

    total = sum(frontier[f] - base[f] for f in INTELLIGENCE_FAMILIES)
    body = {
        "target_id": target.model_id,
        "gains": {k: v.to_dict() for k, v in gains.items()},
        "acquisition_order": order,
        "best_donor_by_family": best_donor,
        "best_gain_by_family": best_gain,
        "frontier": frontier,
        "total_frontier_gain": total,
    }
    return DonorComparisonReport(
        target_id=target.model_id,
        gains=gains,
        acquisition_order=tuple(order),
        best_donor_by_family=best_donor,
        best_gain_by_family=best_gain,
        frontier=frontier,
        total_frontier_gain=total,
        generated_at_et=now_et_iso(),
        sha256_digest=sha256_hex(canonical_json(body)),
    )


# ---------------------------------------------------------------------------
# Shared Common Intelligence Extraction Engine
# ---------------------------------------------------------------------------

EXTRACTION_STAGES: tuple[str, ...] = (
    "static_weight_analyze",
    "checkpoint_diff",
    "activation_probe",
    "feature_discover",
    "cross_model_align",
    "causal_intervene",
    "verify",
    "register",
)
STATIC_STAGES = frozenset({"static_weight_analyze", "checkpoint_diff"})
BEHAVIORAL_STAGES = frozenset({"activation_probe", "feature_discover", "cross_model_align"})
CAUSAL_STAGES = frozenset({"causal_intervene", "verify"})
LIVE_STAGES = BEHAVIORAL_STAGES | CAUSAL_STAGES

#: Highest evidence status each stage family is epistemically allowed to establish.
STAGE_EVIDENCE_CEILING: Mapping[str, CausalEvidenceStatus] = types.MappingProxyType(
    {
        **{s: CausalEvidenceStatus.static_clue for s in STATIC_STAGES},
        **{s: CausalEvidenceStatus.behavioral_observed for s in BEHAVIORAL_STAGES},
        **{s: CausalEvidenceStatus.causally_verified for s in CAUSAL_STAGES},
        "register": CausalEvidenceStatus.static_clue,
    }
)


@dataclass
class StageOutcome:
    """What a stage handler reports. ``claimed_status`` is only audited, never trusted."""

    passed: bool = True
    evidence: dict[str, Any] = field(default_factory=dict)
    causal_effect_size: float | None = None
    claimed_status: CausalEvidenceStatus | str | None = None
    notes: str = ""


@dataclass
class ExtractionRequest:
    asset_id: str
    family: IntelligenceFamily | str
    name: str
    version: str = "1.0.0"
    portability: PortabilityTier | str = PortabilityTier.adapted
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    preconditions: list[str] = field(default_factory=list)
    donor_provenance: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)
    transfer_score: float = 0.0
    compute_cost_usd: float = 0.0


@dataclass
class StageContext:
    stage: str
    request: ExtractionRequest
    state: dict[str, Any]
    live_execution: bool
    evidence_so_far: CausalEvidenceStatus
    previous: tuple["StageRecord", ...]


StageHandler = Callable[[StageContext], "StageOutcome | Mapping[str, Any] | None"]


@dataclass(frozen=True)
class StageRecord:
    stage: str
    status: str  # executed | failed | skipped | blocked
    passed: bool
    reason: str
    evidence_ceiling: str
    evidence_after: str
    causal_effect_size: float | None
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "passed": self.passed,
            "reason": self.reason,
            "evidence_ceiling": self.evidence_ceiling,
            "evidence_after": self.evidence_after,
            "causal_effect_size": self.causal_effect_size,
            "evidence": copy.deepcopy(self.evidence),
        }


@dataclass(frozen=True)
class ExtractionRunReport:
    asset_id: str
    family: str
    stage_records: tuple[StageRecord, ...]
    final_evidence_status: CausalEvidenceStatus
    proven_by_static_only: list[str]
    requires_live_execution: list[str]
    violations: list[dict[str, Any]]
    live_execution: bool
    max_stage: str | None
    registered: bool
    registration_blocked_reason: str | None
    asset: PortableIntelligenceAsset | None
    created_at_et: str
    sha256_digest: str

    def record(self, stage: str) -> StageRecord:
        for rec in self.stage_records:
            if rec.stage == stage:
                return rec
        raise KeyError(stage)

    def to_dict(self) -> dict[str, Any]:
        return {
            **_report_body(self),
            "created_at_et": self.created_at_et,
            "sha256_digest": self.sha256_digest,
            "asset": self.asset.to_dict() if self.asset else None,
        }


def _report_body(rep: "ExtractionRunReport") -> dict[str, Any]:
    return {
        "asset_id": rep.asset_id,
        "family": rep.family,
        "stage_records": [r.to_dict() for r in rep.stage_records],
        "final_evidence_status": rep.final_evidence_status.value,
        "proven_by_static_only": list(rep.proven_by_static_only),
        "requires_live_execution": list(rep.requires_live_execution),
        "violations": copy.deepcopy(rep.violations),
        "live_execution": rep.live_execution,
        "max_stage": rep.max_stage,
        "registered": rep.registered,
        "registration_blocked_reason": rep.registration_blocked_reason,
        "asset_digest": rep.asset.sha256_digest if rep.asset else None,
    }


def _coerce_outcome(raw: Any) -> StageOutcome | None:
    if raw is None:
        return None
    if isinstance(raw, StageOutcome):
        return raw
    if isinstance(raw, Mapping):
        allowed = {"passed", "evidence", "causal_effect_size", "claimed_status", "notes"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown outcome keys: {sorted(unknown)}")
        return StageOutcome(**dict(raw))
    raise TypeError(f"stage handler returned unsupported type {type(raw).__name__}")


class CommonExtractionEngine:
    """Ordered 8-stage extraction pipeline with explicit epistemic ceilings.

    * static stages can establish at most ``static_clue``;
    * behavioural stages (live) at most ``behavioral_observed``;
    * only live ``causal_intervene`` (effect >= ``min_effect_size``) followed by a passing
      live ``verify`` yields ``causally_verified``. A failing ``verify`` yields ``rejected``.

    The engine derives status from stage pass/fail itself; a handler's ``claimed_status`` is
    audited and, if it exceeds the stage ceiling, logged as ``causal_gating_violation`` and
    clamped. Everything fails closed: unknown handler results, missing handlers and
    ``live_execution=False`` never raise the evidence status.
    """

    def __init__(
        self,
        handlers: Mapping[str, StageHandler] | None = None,
        *,
        min_effect_size: float = 0.05,
        require_causal_verification: bool = True,
    ) -> None:
        handlers = dict(handlers or {})
        unknown = set(handlers) - set(EXTRACTION_STAGES)
        if unknown:
            raise ValueError(f"unknown stage handlers: {sorted(unknown)}")
        if not math.isfinite(min_effect_size) or min_effect_size < 0:
            raise ValueError("min_effect_size must be finite and >= 0")
        self.handlers = handlers
        self.min_effect_size = float(min_effect_size)
        self.require_causal_verification = bool(require_causal_verification)

    def run(
        self,
        request: ExtractionRequest,
        *,
        live_execution: bool = False,
        max_stage: str | None = None,
        endpoint: str | int | None = None,
        registry: UniversalIntelligenceRegistry | None = None,
        handlers: Mapping[str, StageHandler] | None = None,
    ) -> ExtractionRunReport:
        assert_not_prod_endpoint(endpoint)
        assert_safe_metadata(request.donor_provenance, "$.request.donor_provenance")
        assert_safe_metadata(request.payload, "$.request.payload")
        if max_stage is not None and max_stage not in EXTRACTION_STAGES:
            raise ValueError(f"unknown max_stage {max_stage!r}")
        fam = IntelligenceFamily(request.family)
        active = dict(self.handlers)
        if handlers:
            unknown = set(handlers) - set(EXTRACTION_STAGES)
            if unknown:
                raise ValueError(f"unknown stage handlers: {sorted(unknown)}")
            active.update(handlers)

        status = CausalEvidenceStatus.static_clue
        state: dict[str, Any] = {}
        records: list[StageRecord] = []
        violations: list[dict[str, Any]] = []
        halted: str | None = None
        past_limit = False
        behavioral_done = False
        intervention_done = False
        asset: PortableIntelligenceAsset | None = None
        registered = False
        blocked_reason: str | None = None

        def add(stage: str, st: str, passed: bool, reason: str, effect: float | None = None,
                evidence: dict[str, Any] | None = None) -> None:
            records.append(
                StageRecord(
                    stage=stage, status=st, passed=passed, reason=reason,
                    evidence_ceiling=STAGE_EVIDENCE_CEILING[stage].value,
                    evidence_after=status.value, causal_effect_size=effect,
                    evidence=evidence or {},
                )
            )

        for stage in EXTRACTION_STAGES:
            if past_limit:
                add(stage, "skipped", False, "beyond_max_stage")
                continue
            if max_stage == stage:
                past_limit = True

            if stage == "register":
                if status == CausalEvidenceStatus.rejected:
                    blocked_reason = "evidence_rejected"
                elif halted:
                    add(stage, "skipped", False, f"upstream_failure:{halted}")
                    continue
                elif self.require_causal_verification and status != CausalEvidenceStatus.causally_verified:
                    blocked_reason = "causal_verification_required"
                if blocked_reason:
                    add(stage, "blocked", False, blocked_reason)
                    continue
                asset = PortableIntelligenceAsset(
                    asset_id=request.asset_id,
                    family=fam,
                    layer=FAMILY_TO_LAYER[fam.value],
                    name=request.name,
                    version=request.version,
                    portability=request.portability,
                    input_schema=copy.deepcopy(request.input_schema),
                    output_schema=copy.deepcopy(request.output_schema),
                    preconditions=list(request.preconditions),
                    donor_provenance=copy.deepcopy(request.donor_provenance),
                    causal_evidence_status=status,
                    transfer_score=request.transfer_score,
                    compute_cost_usd=request.compute_cost_usd,
                    payload={
                        **copy.deepcopy(request.payload),
                        "extraction": {
                            "stages_passed": [r.stage for r in records if r.passed],
                            "live_execution": live_execution,
                        },
                    },
                )
                if registry is not None:
                    registry.register(asset, endpoint=endpoint)
                registered = True
                add(stage, "executed", True, "registered" if registry is not None else "asset_built")
                continue

            if halted:
                add(stage, "skipped", False, f"upstream_failure:{halted}")
                continue
            if stage in LIVE_STAGES and not live_execution:
                add(stage, "blocked", False, "live_execution_required")
                continue
            if stage == "causal_intervene" and not behavioral_done:
                add(stage, "blocked", False, "behavioral_evidence_required")
                continue
            if stage == "verify" and not intervention_done:
                add(stage, "blocked", False, "causal_intervention_required")
                continue
            handler = active.get(stage)
            if handler is None:
                add(stage, "skipped", False, "no_handler")
                continue

            ctx = StageContext(stage, request, state, live_execution, status, tuple(records))
            try:
                outcome = _coerce_outcome(handler(ctx))
            except ProdEndpointBlockedError:
                raise
            except Exception as exc:  # noqa: BLE001 - handler faults fail the stage, not the engine
                outcome = StageOutcome(passed=False, notes=f"handler_exception:{type(exc).__name__}")
            if outcome is None:
                outcome = StageOutcome(passed=False, notes="handler_returned_none")
            assert_safe_metadata(outcome.evidence, f"$.stage.{stage}.evidence")
            effect = outcome.causal_effect_size
            if effect is not None:
                if isinstance(effect, bool) or not isinstance(effect, (int, float)) or not math.isfinite(effect):
                    outcome = StageOutcome(passed=False, notes="non_finite_effect_size")
                    effect = None
                else:
                    effect = float(effect)

            if outcome.claimed_status is not None:
                try:
                    claimed = CausalEvidenceStatus(outcome.claimed_status)
                except ValueError:
                    claimed = None
                ceiling = STAGE_EVIDENCE_CEILING[stage]
                if claimed is None or (
                    claimed in _EVIDENCE_RANK and _EVIDENCE_RANK[claimed] > _EVIDENCE_RANK[ceiling]
                ):
                    violations.append(
                        {
                            "kind": "causal_gating_violation",
                            "stage": stage,
                            "claimed": str(getattr(outcome.claimed_status, "value", outcome.claimed_status)),
                            "clamped_to": ceiling.value,
                            "live_execution": live_execution,
                        }
                    )

            ok = bool(outcome.passed)
            reason = outcome.notes or ("passed" if ok else "handler_reported_failure")
            if ok and stage == "causal_intervene" and (effect is None or effect < self.min_effect_size):
                ok = False
                reason = "effect_size_below_threshold"
            if ok:
                if stage in BEHAVIORAL_STAGES:
                    behavioral_done = True
                    if status == CausalEvidenceStatus.static_clue:
                        status = CausalEvidenceStatus.behavioral_observed
                elif stage == "causal_intervene":
                    intervention_done = True
                elif stage == "verify":
                    status = CausalEvidenceStatus.causally_verified
                add(stage, "executed", True, reason, effect, copy.deepcopy(outcome.evidence))
            else:
                if stage == "verify":
                    status = CausalEvidenceStatus.rejected
                halted = stage
                add(stage, "failed", False, reason, effect, copy.deepcopy(outcome.evidence))

        proven_static = [r.stage for r in records if r.stage in STATIC_STAGES and r.passed]
        needs_live = [r.stage for r in records if r.stage in LIVE_STAGES and r.status in ("blocked", "skipped")]
        if status == CausalEvidenceStatus.rejected:
            blocked_reason = blocked_reason or "evidence_rejected"
        if not registered and blocked_reason is None:
            last = records[-1]
            if last.stage == "register" and last.status == "skipped":
                blocked_reason = last.reason
        report = ExtractionRunReport(
            asset_id=request.asset_id,
            family=fam.value,
            stage_records=tuple(records),
            final_evidence_status=status,
            proven_by_static_only=proven_static,
            requires_live_execution=needs_live,
            violations=violations,
            live_execution=live_execution,
            max_stage=max_stage,
            registered=registered,
            registration_blocked_reason=blocked_reason,
            asset=asset,
            created_at_et=now_et_iso(),
            sha256_digest="",
        )
        digest = sha256_hex(canonical_json(_report_body(report)))
        object.__setattr__(report, "sha256_digest", digest)
        return report


__all__ = [
    "SCHEMA_VERSION", "ET_ZONE", "now_et_iso", "ensure_et_timestamp",
    "canonical_json", "sha256_hex", "stable_asset_id",
    "PROD_PORT", "BLOCKED_PROD_IDENTIFIERS", "ProdEndpointBlockedError",
    "assert_not_prod_endpoint", "assert_safe_metadata",
    "IntelligenceLayer", "IntelligenceFamily", "INTELLIGENCE_LAYERS", "INTELLIGENCE_FAMILIES",
    "FAMILY_TO_LAYER", "PortabilityTier", "CausalEvidenceStatus",
    "AssetIntegrityError", "RejectedAssetError", "PortableIntelligenceAsset", "build_asset",
    "UniversalIntelligenceRegistry",
    "PROFILE_METRICS", "DimensionProfile", "ModelIntelligenceFingerprint",
    "DonorGain", "DonorComparisonReport", "compare_donor_fingerprints",
    "EXTRACTION_STAGES", "STATIC_STAGES", "BEHAVIORAL_STAGES", "CAUSAL_STAGES", "LIVE_STAGES",
    "STAGE_EVIDENCE_CEILING", "StageOutcome", "ExtractionRequest", "StageContext", "StageHandler",
    "StageRecord", "ExtractionRunReport", "CommonExtractionEngine",
]
